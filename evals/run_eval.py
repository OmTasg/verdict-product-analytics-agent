"""Quota-safe deterministic evaluation harness for the 8 planted scenarios.

Usage:
    python evals/run_eval.py
    python evals/run_eval.py --subset 3 --no-critic
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from analytics_agent.agent import run_investigation

EVALS_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVALS_DIR / "questions.json"
RESULTS_DIR = EVALS_DIR / "results"


def _git_commit_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - best-effort metadata lookup
        return "unknown"


def _normalize_text(text: str) -> str:
    """Lowercase, strip Markdown emphasis/code markers, and collapse whitespace."""
    cleaned = re.sub(r"[*`_]+", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def score_item(item: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Score a single investigation deterministically without any extra LLM calls."""
    tool_log = list(result.get("tool_log") or [])
    tools_used = {str(entry.get("tool", "")) for entry in tool_log}
    sql_queries = [
        _normalize_text(str((entry.get("args") or {}).get("query", "")))
        for entry in tool_log
        if str(entry.get("tool", "")) == "run_sql"
    ]
    all_sql = " ".join(sql_queries)
    memo_norm = _normalize_text(str(result.get("final_memo") or ""))

    required_tools: list[str] = list(item.get("required_tools") or [])
    missing_tools = [t for t in required_tools if t not in tools_used]
    tools_ok = len(missing_tools) == 0

    required_sql_any: list[str] = list(item.get("required_sql_any") or [])
    sql_ok = (
        True
        if not required_sql_any
        else any(_normalize_text(pattern) in all_sql for pattern in required_sql_any)
    )

    must_mention_any: list[list[str]] = list(item.get("must_mention_any") or [])
    missed_groups: list[list[str]] = [
        group
        for group in must_mention_any
        if not any(_normalize_text(p) in memo_norm for p in group)
    ]
    findings_ok = len(missed_groups) == 0

    forbidden_phrases: list[str] = list(item.get("forbidden_phrases") or [])
    triggered_traps = [p for p in forbidden_phrases if _normalize_text(p) in memo_norm]
    no_trap_ok = len(triggered_traps) == 0

    grounding_rate = (result.get("grounding_report") or {}).get("grounding_rate")

    return {
        "scenario_id": item["scenario_id"],
        "tools_ok": tools_ok,
        "sql_ok": sql_ok,
        "findings_ok": findings_ok,
        "no_trap_ok": no_trap_ok,
        "passed": tools_ok and sql_ok and findings_ok and no_trap_ok,
        "missing_tools": missing_tools,
        "missing_sql_any": [] if sql_ok else required_sql_any,
        "missed_findings": missed_groups,
        "triggered_traps": triggered_traps,
        "step_count": int(result.get("step_count") or 0),
        "critic_rounds": int(result.get("critic_rounds") or 0),
        "grounding_rate": grounding_rate,
        "trace_path": result.get("trace_path"),
    }


def _print_summary(scores: list[dict[str, Any]], *, enable_critic: bool) -> None:
    header = (
        f"\n{'Scenario':<26} {'Pass':>5} {'Tools':>6} {'Find':>5} {'Trap':>5} "
        f"{'Steps':>5} {'Crit':>5} {'Grnd':>6} {'Sec':>6}"
    )
    print(header)
    print("-" * len(header))
    for s in scores:
        rate = s["grounding_rate"]
        grnd = f"{rate:.0%}" if isinstance(rate, (int, float)) else "-"
        print(
            f"{s['scenario_id']:<26} "
            f"{'PASS' if s['passed'] else 'FAIL':>5} "
            f"{'OK' if s['tools_ok'] else 'MISS':>6} "
            f"{'OK' if s['findings_ok'] else 'MISS':>5} "
            f"{'OK' if s['no_trap_ok'] else 'FAIL':>5} "
            f"{s['step_count']:>5} "
            f"{s['critic_rounds']:>5} "
            f"{grnd:>6} "
            f"{s['latency_sec']:>6.1f}"
        )
    passed = sum(1 for s in scores if s["passed"])
    total = len(scores)
    pct = (passed / total * 100.0) if total else 0.0
    print("-" * len(header))
    print(f"Critic enabled: {enable_critic} | Aggregate pass rate: {passed}/{total} ({pct:.1f}%)\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic evaluation across the 8 planted analytics scenarios."
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Run only the first N questions (default: all 12).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help=(
            "Comma-separated scenario IDs to run "
            "(e.g. olist_repeat_buyers,exp_guardrail_regression)."
        ),
    )
    parser.add_argument(
        "--no-critic",
        action="store_true",
        help="Disable the adversarial critic node for ablation runs.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
        help="Maximum investigation tool-call steps per question (default: 10).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.5,
        help="Seconds to sleep between questions to respect API rate limits (default: 1.5).",
    )
    args = parser.parse_args()

    questions: list[dict[str, Any]] = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if args.only:
        selected = {s.strip() for s in args.only.split(",") if s.strip()}
        questions = [q for q in questions if q["scenario_id"] in selected]
        unknown = sorted(selected - {q["scenario_id"] for q in questions})
        if unknown:
            raise ValueError(f"Unknown scenario_id(s) in --only: {', '.join(unknown)}")
    elif args.subset is not None:
        questions = questions[: max(0, args.subset)]

    enable_critic = not args.no_critic
    scores: list[dict[str, Any]] = []
    for idx, item in enumerate(questions):
        print(f"[{idx + 1}/{len(questions)}] Running {item['scenario_id']}...")
        t0 = time.perf_counter()
        result = run_investigation(
            item["question"],
            max_steps=args.max_steps,
            enable_critic=enable_critic,
            save_trace=True,
        )
        latency_sec = round(time.perf_counter() - t0, 2)
        score = score_item(item, result)
        score["latency_sec"] = latency_sec
        scores.append(score)

        if idx < len(questions) - 1 and args.sleep > 0:
            time.sleep(args.sleep)

    _print_summary(scores, enable_critic=enable_critic)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"eval_{stamp}.json"
    passed = sum(1 for s in scores if s["passed"])
    total = len(scores)
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_sha(),
        "enable_critic": enable_critic,
        "max_steps": args.max_steps,
        "questions_run": total,
        "questions_passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "results": scores,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved eval report to {out_path}")


if __name__ == "__main__":
    main()
