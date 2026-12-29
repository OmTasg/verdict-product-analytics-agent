"""CLI entry point for running a product analytics investigation.

Usage:
    python scripts/run_cli.py "Analyze exp_checkout_srm and tell me if we should ship."
"""

from __future__ import annotations

import argparse

from analytics_agent.agent import run_investigation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Product Analytics Agent CLI.")
    parser.add_argument("question", help="Analytics question to investigate.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
        help="Maximum investigation tool-call steps (default: 10).",
    )
    parser.add_argument(
        "--no-critic",
        action="store_true",
        help="Disable the adversarial statistical critic node.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Pause and ask a clarifying question when the prompt is genuinely ambiguous.",
    )
    parser.add_argument(
        "--thread",
        type=str,
        default=None,
        help="Optional session thread ID for multi-turn memory.",
    )
    args = parser.parse_args()

    result = run_investigation(
        args.question,
        max_steps=args.max_steps,
        thread_id=args.thread,
        enable_critic=not args.no_critic,
        auto_clarify=not args.interactive,
        save_trace=True,
    )
    if args.interactive and result.get("needs_clarification"):
        print(f"\nClarifying question: {result['clarifying_question']}")
        answer = input("Your clarification: ").strip()
        clarified_question = f"{args.question}\nUser clarification: {answer}"
        result = run_investigation(
            clarified_question,
            max_steps=args.max_steps,
            thread_id=args.thread,
            enable_critic=not args.no_critic,
            auto_clarify=True,
            save_trace=True,
        )
    grounding_rate = result.get("grounding_report", {}).get("grounding_rate", 1.0)
    critic_verdict = result.get("critic_verdict") or {}
    if result["critic_rounds"] > 0:
        critic_label = (
            f"{'PASS' if critic_verdict.get('passed') else 'FAIL'} "
            f"({result['critic_rounds']} round(s))"
        )
    else:
        critic_label = "OFF" if not result.get("enable_critic", True) else "SKIPPED (0 rounds)"

    parts: list[str] = []
    if result.get("thread_id"):
        parts.append(f"Thread: {result['thread_id']}")
    parts.append(f"Steps: {result['step_count']}/{result['max_steps']}")
    parts.append(f"Critic: {critic_label}")
    parts.append(f"Grounding: {grounding_rate:.1%}")
    print("\n" + " | ".join(parts))

    if result.get("assumptions"):
        print("Assumptions:")
        for a in result["assumptions"]:
            print(f"  - {a}")

    print("\n=== Hypotheses ===")
    for h in result["hypotheses"]:
        print(f"- {h}")

    if result["chart_paths"]:
        print("\nCharts:")
        for path in result["chart_paths"]:
            print(f"  - {path}")

    print("\n=== Final Memo ===\n")
    print(result["final_memo"])
    print(f"\nTrace saved to: {result['trace_path']}\n")


if __name__ == "__main__":
    main()
