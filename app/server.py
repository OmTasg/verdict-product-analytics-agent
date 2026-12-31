"""FastAPI backend serving the Product Analytics Agent showcase and SSE stream.

Run locally:
    uvicorn app.server:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "marketplace.duckdb"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "config" / "metrics.yaml"
DEFAULT_TRACES_DIR = PROJECT_ROOT / "outputs" / "traces"
DEFAULT_SESSIONS_DB = PROJECT_ROOT / "outputs" / "sessions.db"
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
DEMO_TRACES_DIR = PROJECT_ROOT / "demo_traces"
ANALYTICS_SAMPLES_PATH = DEMO_TRACES_DIR / "analytics_samples.json"
SAMPLE_FALLBACK_NOTE = (
    "Showing real 15-row sample. Clone & run scripts/ingest_olist.py locally for full 99k rows."
)
EVAL_RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
GROUND_TRUTH_PATH = PROJECT_ROOT / "evals" / "ground_truth.json"
DQ_REPORT_PATH = PROJECT_ROOT / "docs" / "DATA_QUALITY.md"

ALLOW_SERVER_KEY = os.getenv("ALLOW_SERVER_KEY", "true").lower() == "true"
BYOK_MISSING_KEY_MSG = (
    "Live Mode requires your own Gemini API key. "
    "Click 'API Key & Safety Guide' to add one, or browse Replay Demos."
)

DEMO_TITLES: dict[str, str] = {
    "simpsons_paradox": "Simpson's Paradox",
    "guardrail_regression": "Guardrail Regression",
    "unhappy_customers": "Unhappy Customers",
    "ios_checkout_followup": "iOS 4.2.0 Follow-Up",
}

_SHORT_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "our", "my", "we", "me", "us", "you", "your",
        "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
        "should", "can", "could", "would", "will", "about", "what", "which",
        "why", "how", "who", "when", "where", "most", "for", "of", "in",
        "on", "to", "at", "by", "from", "with", "and", "or", "that", "this",
        "into", "over", "under", "all", "any", "some", "there", "overall",
        "out", "only", "also", "across", "among", "during", "while", "specifically",
        "olist", "store", "tell", "give", "show", "check", "analyze", "analysis",
        "evaluate", "investigate", "accounts", "accounting", "tested", "pressing",
        "present", "important", "new", "focus", "drive", "driven", "placed",
        "more", "than", "very", "launch", "ship", "recommend", "please", "find",
        "explain", "saw", "indicates", "reveals", "shows", "product", "analytics",
        "platform", "data", "result", "results", "single", "issue", "issues",
        "address", "region", "main", "key", "tl", "dr", "tldr", "user",
        "clarification", "classic", "global", "aggregate", "prevent",
        "contrary", "initial", "hypothesis", "actually", "however",
        "suffers", "severe", "because", "massive", "between",
        "brazil", "brazilian", "highest", "lowest", "states",
    }
)


def _strip_markdown(text: str) -> str:
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.S)
    cleaned = re.sub(r"^#+\s*(TL;DR|Executive Summary)?", " ", cleaned, flags=re.I | re.M)
    cleaned = re.sub(r"[`*_~>|#\[\]()]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _short_title(question: str, memo_summary: str = "", max_chars: int = 28) -> str:
    """Produce a concise, typo-resistant 2-4 word Title Case label from memo + question."""
    memo_clean = _strip_markdown(memo_summary or "")
    q_clean = re.sub(r"\bUser clarification:\s*", " ", (question or ""), flags=re.I)
    memo_low = memo_clean.lower()
    combined_low = f"{memo_low} {q_clean.lower()}"

    # Smart crisp labels matched against clean memo prose first (resistant to user typos)
    topic_rules: tuple[tuple[bool, str], ...] = (
        (
            "exp_checkout_srm" in combined_low or "sample ratio mismatch" in memo_low,
            "Checkout SRM Check",
        ),
        (
            "exp_novelty_decay" in combined_low or "novelty effect" in memo_low,
            "Novelty Decay",
        ),
        (
            "exp_simpsons_paradox" in combined_low or "simpson's paradox" in memo_low,
            "Simpson's Paradox",
        ),
        ("exp_guardrail_regression" in combined_low, "Guardrail Regression"),
        ("exp_null_result" in combined_low, "Null Result Test"),
        ("4.2.0" in combined_low and "ios" in combined_low, "iOS 4.2.0 Bug"),
        (
            "canceled order" in memo_low
            or ("time of day" in combined_low and "cancel" in combined_low),
            "Canceled Orders by Time",
        ),
        (
            "repeat-buyer" in memo_low
            or "repeat buyer" in memo_low
            or ("repeat" in combined_low and "customer" in combined_low),
            "Repeat Buyer Rate",
        ),
        (
            "delivery delay" in memo_low and "brazil" in combined_low,
            "Brazil Delivery Delays",
        ),
        (
            "late delivery rate" in memo_low
            or ("on-time delivery" in memo_low and "issue" in memo_low),
            "Late Delivery Drivers",
        ),
        (
            "late" in combined_low and "state" in combined_low and "pareto" in combined_low,
            "Late Delivery States",
        ),
        (
            "order volume and revenue" in memo_low and "state" in memo_low,
            "Top Order States",
        ),
        (
            "delivered revenue" in combined_low
            or ("aov" in combined_low and "delivered" in memo_low),
            "Delivered Revenue & AOV",
        ),
        ("may 2018" in combined_low and "ticket" in combined_low, "May 2018 Ticket Spike"),
        (
            "promo_scraper" in combined_low or ("bot" in combined_low and "session" in memo_low),
            "Bot Traffic Spike",
        ),
        (
            "delivery time" in memo_low or "avg_delivery_days" in memo_low,
            "Delivery Time Analysis",
        ),
        ("unhappy" in combined_low, "Unhappy Customers"),
    )
    for matched, label in topic_rules:
        if matched:
            return label

    # Prefer the clean assistant memo summary over raw typo-prone user input
    source = memo_clean[:240] if len(memo_clean) >= 24 else q_clean.strip()
    source = re.sub(
        r"^(an analysis of|product analytics|the|a|based on|looking at|summary of)\s+",
        "",
        source,
        flags=re.I,
    )
    cleaned = re.sub(r"[?!.,:;\"'~()\-–—/%$]+", " ", source)
    tokens = [
        w
        for w in cleaned.split()
        if w
        and len(w) > 2
        and w.lower() not in _SHORT_TITLE_STOPWORDS
        and not re.match(r"^\d+([.,]\d+)?%?$", w)
    ]
    if not tokens:
        from analytics_agent.agent.graph import make_trace_title

        return make_trace_title(q_clean or question, max_chars=max_chars)

    words = tokens[:4]
    formatted: list[str] = []
    for w in words:
        if "_" in w or any(ch.isdigit() for ch in w) or (w.isupper() and len(w) <= 4):
            formatted.append(w)
        else:
            formatted.append(w[:1].upper() + w[1:].lower())
    title = " ".join(formatted)
    if len(title) > max_chars:
        trimmed = title[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;-")
        title = f"{trimmed or title[: max_chars - 1]}…"
    return title


def _extract_llm_text(content: Any) -> str:
    """Extract plain text from string or multimodal list-of-blocks LLM responses."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return ""


def _clean_llm_title(raw: str, max_chars: int = 42) -> str:
    if not raw or "'type':" in raw or '"type":' in raw or raw.lstrip().startswith(("[{", "{")):
        return ""
    text = re.sub(r"[`*_#\n\r]+", " ", raw)
    text = re.sub(r"\s+", " ", text).strip(" \"'.,:;-–—")
    if not text:
        return ""
    if len(text) > max_chars:
        trimmed = text[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;-")
        text = trimmed or text[: max_chars - 1]
    return text


def _generate_chat_title(
    question: str,
    final_memo: str = "",
    api_key: str | None = None,
) -> str:
    """Generate a short, typo-free descriptive title via Gemini, with deterministic fallback."""
    fallback = _short_title(question, final_memo)
    if not api_key or (not question.strip() and not final_memo.strip()):
        return fallback
    try:
        from analytics_agent.llm import get_chat_model

        model = get_chat_model(api_key=api_key)
        memo_section = (
            f"\n\nExecutive summary: {final_memo.strip()[:500]}"
            if final_memo.strip()
            else ""
        )
        prompt = (
            "Write a crisp, descriptive 3 to 5 word Title Case chat title for this analytics "
            "question. Highlight the core metric or problem AND the segment, experiment, or "
            "region so someone scanning a sidebar instantly understands the topic. Fix ALL "
            "user typos and ignore filler like 'hh' or 'User clarification:'. Avoid vague "
            "fragments like 'Brazil Customer' or 'Data Analysis'. Return ONLY the title text, "
            "no quotes, no trailing period, max 38 characters.\n\n"
            "Examples:\n"
            "- 'wut is teh mst important issue causign dcustomer dissatisfaction in sp brazil' "
            "-> SP Dissatisfaction Drivers\n"
            "- 'overall cvr up in exp_simpsons_paradox should we launch' "
            "-> Simpson's Paradox Launch Risk\n"
            "- 'what time of day accounts for most canceled orders' "
            "-> Canceled Orders by Time\n\n"
            f"User question: {question.strip()[:280]}{memo_section}"
        )
        resp = model.invoke(prompt)
        raw_text = _extract_llm_text(getattr(resp, "content", resp))
        cleaned = _clean_llm_title(raw_text, max_chars=42)
        return cleaned or fallback
    except Exception:  # noqa: BLE001 - title generation must never fail an investigation
        return fallback


def _persist_auto_title(
    thread_id: str | None,
    question: str,
    final_memo: str,
    api_key: str | None,
) -> str:
    """Return a clean title and save it on the thread unless the user already renamed it."""
    from analytics_agent.agent.session_store import get_thread_meta, rename_thread

    if thread_id:
        meta = get_thread_meta(thread_id, db_path=DEFAULT_SESSIONS_DB)
        if meta.get("custom_title"):
            return str(meta["custom_title"])
    title = _generate_chat_title(question, final_memo, api_key=api_key)
    if thread_id and title:
        rename_thread(thread_id, title, db_path=DEFAULT_SESSIONS_DB)
    return title

app = FastAPI(title="verdict API", version="0.3.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class InvestigateRequest(BaseModel):
    """Payload for POST /api/investigate and /api/investigate/stream."""

    question: str = Field(min_length=1, description="Analytics question to investigate.")
    thread_id: str | None = Field(default=None, description="Optional multi-turn thread ID.")
    enable_critic: bool = Field(default=True, description="Run the adversarial Critic node.")
    auto_clarify: bool = Field(
        default=False,
        description="If False, return clarifying_question on genuinely ambiguous prompts.",
    )
    max_steps: int = Field(default=10, ge=1, le=20)


class ThreadUpdateRequest(BaseModel):
    """Payload for PATCH /api/threads/{thread_id}."""

    title: str | None = Field(default=None, max_length=80)
    pinned: bool | None = None


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _load_allowed_tables() -> dict[str, dict[str, Any]]:
    if not DEFAULT_METRICS_PATH.exists():
        return {}
    raw = yaml.safe_load(DEFAULT_METRICS_PATH.read_text(encoding="utf-8")) or {}
    tables = raw.get("tables") or {}
    return {
        name: info
        for name, info in tables.items()
        if isinstance(info, dict) and name.startswith(("analytics.", "experiments."))
    }


def _compute_ablation_metrics(report: dict[str, Any]) -> dict[str, float | int]:
    rows: list[dict[str, Any]] = list(report.get("results") or [])
    questions_run = int(report.get("questions_run") or len(rows))
    questions_passed = int(
        report.get("questions_passed")
        if report.get("questions_passed") is not None
        else sum(1 for r in rows if r.get("passed"))
    )
    if not rows:
        return {
            "questions_run": questions_run,
            "questions_passed": questions_passed,
            "pass_rate": 0.0,
            "avg_grounding": 0.0,
            "avg_steps": 0.0,
            "avg_latency": 0.0,
        }
    groundings = [
        float(r["grounding_rate"])
        for r in rows
        if isinstance(r.get("grounding_rate"), (int, float))
    ]
    latencies = [
        float(r["latency_sec"])
        for r in rows
        if isinstance(r.get("latency_sec"), (int, float))
    ]
    steps = [float(r.get("step_count") or 0) for r in rows]
    return {
        "questions_run": questions_run,
        "questions_passed": questions_passed,
        "pass_rate": round(float(report.get("pass_rate") or 0.0) * 100.0, 2),
        "avg_grounding": round((sum(groundings) / len(groundings) * 100.0), 2)
        if groundings
        else 0.0,
        "avg_steps": round(sum(steps) / len(steps), 2),
        "avg_latency": round((sum(latencies) / len(latencies)), 2) if latencies else 0.0,
    }


def _chart_urls(data: dict[str, Any]) -> list[str]:
    """Convert saved chart_paths into safe /api/charts/{filename} URLs."""
    urls: list[str] = []
    for raw_path in data.get("chart_paths") or []:
        name = Path(str(raw_path)).name
        if name and (CHARTS_DIR / name).exists():
            urls.append(f"/api/charts/{name}")
    return urls


def _with_charts(data: dict[str, Any]) -> dict[str, Any]:
    """Attach derived chart URLs and ensure a short human-readable title is present."""
    existing_title = str(data.get("title") or "").strip()
    title = existing_title or _short_title(
        str(data.get("question") or ""),
        str(data.get("final_memo") or ""),
    )
    enriched: dict[str, Any] = {**data, "title": title, "charts": _chart_urls(data)}
    raw_turns = data.get("turns")
    if isinstance(raw_turns, list):
        enriched["turns"] = [
            {**t, "charts": _chart_urls(t)} if isinstance(t, dict) else t
            for t in raw_turns
        ]
    return enriched


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _parse_iso_ts(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError:
        return None


def _thread_items(db_path: Path = DEFAULT_SESSIONS_DB) -> list[dict[str, Any]]:
    """Return thread IDs paired with titles, pin state, turn counts, and last timestamp."""
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(str(db_path)) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS thread_meta (
                    thread_id TEXT PRIMARY KEY,
                    custom_title TEXT,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            rows = con.execute(
                """
                SELECT
                    t.thread_id,
                    first_row.question,
                    first_row.memo_summary,
                    t.turn_count,
                    last_row.created_at,
                    m.custom_title,
                    COALESCE(m.pinned, 0) AS pinned
                FROM (
                    SELECT
                        thread_id,
                        MIN(id) AS first_id,
                        MAX(id) AS last_id,
                        COUNT(*) AS turn_count
                    FROM session_turns
                    GROUP BY thread_id
                ) AS t
                JOIN session_turns AS first_row ON first_row.id = t.first_id
                JOIN session_turns AS last_row ON last_row.id = t.last_id
                LEFT JOIN thread_meta AS m ON m.thread_id = t.thread_id
                ORDER BY COALESCE(m.pinned, 0) DESC, last_row.created_at DESC, t.last_id DESC
                """
            ).fetchall()
    except sqlite3.Error:
        return []
    return [
        {
            "thread_id": str(tid),
            "id": str(tid),
            "question": str(q),
            "title": (
                str(custom_title).strip()
                if custom_title and str(custom_title).strip()
                else _short_title(str(q), str(memo_summary or ""))
            ),
            "pinned": bool(pinned),
            "turn_count": int(turn_count),
            "updated_at": str(updated_at),
        }
        for tid, q, memo_summary, turn_count, updated_at, custom_title, pinned in rows
    ]


def _load_traces_for_thread(thread_id: str) -> list[tuple[Path, dict[str, Any]]]:
    """Load saved trace JSONs belonging to `thread_id` from outputs/traces/."""
    if not DEFAULT_TRACES_DIR.exists():
        return []
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(DEFAULT_TRACES_DIR.glob("trace_*.json")):
        data = _load_json(path)
        if data and str(data.get("thread_id") or "") == thread_id:
            matches.append((path, data))
    return matches


def _match_trace_for_turn(
    question: str,
    created_at: str,
    candidates: list[tuple[Path, dict[str, Any]]],
    used_paths: set[Path],
) -> tuple[Path, dict[str, Any]] | None:
    """Pick the best unused trace matching `question` and closest timestamp."""
    turn_ts = _parse_iso_ts(created_at)
    q_norm = question.strip()

    best: tuple[Path, dict[str, Any]] | None = None
    best_score: tuple[int, float] | None = None
    for path, data in candidates:
        if path in used_paths:
            continue
        exact_q = 0 if str(data.get("question") or "").strip() == q_norm else 1
        trace_ts = _parse_iso_ts(str(data.get("timestamp") or ""))
        diff = (
            abs(trace_ts - turn_ts)
            if (trace_ts is not None and turn_ts is not None)
            else 1e12
        )
        score = (exact_q, diff)
        # Only accept a non-exact question match when timestamp is within 5 minutes
        if exact_q == 1 and diff > 300.0:
            continue
        if best_score is None or score < best_score:
            best_score = score
            best = (path, data)
    return best


@app.get("/healthz")
def healthz() -> dict[str, bool]:
    """Lightweight readiness/liveness probe for Render port & health checks."""
    return {"ok": True}


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the frontend SPA entry point without stale browser caching."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="app/static/index.html not found.")
    return FileResponse(
        str(INDEX_HTML),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/charts/{filename}")
def serve_chart(filename: str) -> FileResponse:
    """Safely serve generated PNG charts from outputs/charts/."""
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid chart filename.")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    target = (CHARTS_DIR / filename).resolve()
    if target.parent != CHARTS_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail=f"Chart '{filename}' not found.")
    return FileResponse(str(target), media_type="image/png")


@app.get("/api/demos")
def get_demos() -> dict[str, Any]:
    """List curated saved traces in demo_traces/."""
    demos: list[dict[str, Any]] = []
    if DEMO_TRACES_DIR.exists():
        for path in sorted(DEMO_TRACES_DIR.glob("*.json")):
            if path == ANALYTICS_SAMPLES_PATH:
                continue
            data = _load_json(path)
            if not data or not str(data.get("question") or "").strip():
                continue
            demo_id = path.stem
            grounding_rate = (data.get("grounding_report") or {}).get("grounding_rate")
            critic_verdict = data.get("critic_verdict") or {}
            title = DEMO_TITLES.get(demo_id) or _short_title(str(data.get("question") or ""))
            demos.append(
                {
                    "id": demo_id,
                    "title": title,
                    "filename": path.name,
                    "question": data.get("question", ""),
                    "thread_id": data.get("thread_id"),
                    "steps": int(data.get("step_count") or 0),
                    "critic_rounds": int(data.get("critic_rounds") or 0),
                    "critic_passed": critic_verdict.get("passed"),
                    "grounding_rate": grounding_rate,
                    "charts": _chart_urls(data),
                }
            )
    return {"demos": demos}


@app.get("/api/demos/{demo_id}")
def get_demo(demo_id: str) -> dict[str, Any]:
    """Return the full JSON trace for a single demo."""
    stem = Path(demo_id).stem
    if not stem or "/" in demo_id or "\\" in demo_id or ".." in demo_id:
        raise HTTPException(status_code=400, detail="Invalid demo_id.")
    if stem == ANALYTICS_SAMPLES_PATH.stem:
        raise HTTPException(status_code=404, detail=f"Demo trace '{demo_id}' not found.")
    target = (DEMO_TRACES_DIR / f"{stem}.json").resolve()
    if target.parent != DEMO_TRACES_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail=f"Demo trace '{demo_id}' not found.")
    data = _load_json(target)
    if data is None:
        raise HTTPException(status_code=500, detail=f"Failed to parse '{demo_id}'.")
    return _with_charts(data)


@app.get("/api/traps")
def get_traps() -> dict[str, Any]:
    """Return evals/ground_truth.json documenting the 8 planted traps."""
    data = _load_json(GROUND_TRUTH_PATH)
    if data is None:
        raise HTTPException(status_code=404, detail="evals/ground_truth.json not found.")
    return data


@app.get("/api/evals")
def get_evals() -> dict[str, Any]:
    """List saved eval reports (full runs first) and pair the latest Critic ON/OFF suite."""
    reports: list[dict[str, Any]] = []
    if EVAL_RESULTS_DIR.exists():
        for path in sorted(EVAL_RESULTS_DIR.glob("eval_*.json"), reverse=True):
            data = _load_json(path)
            if data is None:
                continue
            reports.append({"filename": path.name, **data})

    max_scenarios = max((len(r.get("results") or []) for r in reports), default=0)
    for report in reports:
        count = len(report.get("results") or [])
        kind = "Full Run" if (max_scenarios > 0 and count == max_scenarios) else "Targeted Run"
        noun = "scenario" if count == 1 else "scenarios"
        critic_label = "ON" if report.get("enable_critic") else "OFF"
        report["scenario_count"] = count
        report["label"] = f"{kind} · {count} {noun} · Critic {critic_label}"

    # Sort largest scenario count first, newest timestamp first within each tier.
    reports.sort(key=lambda r: (r["scenario_count"], str(r.get("filename") or "")), reverse=True)

    # Pick the latest full Critic ON and Critic OFF reports with the largest matching count.
    on_by_count: dict[int, dict[str, Any]] = {}
    off_by_count: dict[int, dict[str, Any]] = {}
    for report in reports:
        count = int(report["scenario_count"])
        if count == 0:
            continue
        if report.get("enable_critic"):
            on_by_count.setdefault(count, report)
        else:
            off_by_count.setdefault(count, report)

    paired_counts = sorted(set(on_by_count) & set(off_by_count), reverse=True)
    ablation: dict[str, Any] | None = None
    if paired_counts:
        pair_n = paired_counts[0]
        on_report = on_by_count[pair_n]
        off_report = off_by_count[pair_n]
        ablation = {
            "scenario_count": pair_n,
            "critic_on_file": on_report["filename"],
            "critic_off_file": off_report["filename"],
            "critic_on": _compute_ablation_metrics(on_report),
            "critic_off": _compute_ablation_metrics(off_report),
        }

    return {"reports": reports, "ablation": ablation}


SCHEMA_FALLBACK_PREVIEW = "\n".join(
    [
        "analytics.dim_customers [VIEW]: customer_id, customer_unique_id, "
        "customer_city, customer_state, customer_zip_code_prefix",
        "analytics.dim_sellers [VIEW]: seller_id, seller_city, seller_state, "
        "seller_zip_code_prefix",
        "analytics.dim_products [VIEW]: product_id, product_category_name, "
        "product_category_english, weight/dimensions",
        "analytics.dim_geolocation [VIEW]: zip_code_prefix, avg_lat, avg_lng, city, state",
        "analytics.fct_orders [VIEW]: order_id, customer_id, status, timestamps, "
        "item_count, item_total, freight_total, order_total, payment_total, "
        "review_score, is_delivered, delivery_days, is_late",
        "analytics.fct_order_items [VIEW]: order_id, order_item_id, product_id, "
        "seller_id, price, freight_value, product_category_english",
        "experiments.exp_assignments [TABLE]: assignment_id, experiment_id, user_id, "
        "variant, device_type, experiment_day, converted, order_value, refunded, review_score",
        "experiments.app_events [TABLE]: event_id, session_id, user_id, event_date, "
        "event_name, platform, app_version, device_type, traffic_source",
        "experiments.support_tickets [TABLE]: ticket_id, user_id, created_at, created_date, "
        "category, platform, app_version, customer_state, severity, resolution_hours",
    ]
)


@app.get("/api/semantic-layer")
def get_semantic_layer() -> dict[str, Any]:
    """Return raw config/metrics.yaml metadata and live get_schema() preview for How It Works."""
    if not DEFAULT_METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="config/metrics.yaml not found.")
    yaml_text = DEFAULT_METRICS_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(yaml_text) or {}
    guidance = list(parsed.get("guidance") or [])
    metrics_count = len(parsed.get("metrics") or {})
    tables_count = len(parsed.get("tables") or {})

    schema_is_live = False
    schema_preview = SCHEMA_FALLBACK_PREVIEW
    if DEFAULT_DB_PATH.exists():
        try:
            from analytics_agent.tools import get_schema

            live = get_schema(db_path=DEFAULT_DB_PATH)
            if live.strip():
                schema_preview = live
                schema_is_live = True
        except Exception:  # noqa: BLE001 - fall back to static preview if DB is partial
            pass

    return {
        "yaml_text": yaml_text,
        "guidance": guidance,
        "metrics_count": metrics_count,
        "tables_count": tables_count,
        "schema_preview": schema_preview,
        "schema_is_live": schema_is_live,
    }


@app.get("/api/tables")
def get_tables() -> dict[str, Any]:
    """List analytics.* and experiments.* tables with descriptions from config/metrics.yaml."""
    allowed = _load_allowed_tables()
    tables = [
        {
            "name": name,
            "schema": name.split(".", 1)[0],
            "grain": info.get("grain", ""),
            "primary_key": info.get("primary_key", []),
            "join_keys": info.get("join_keys", []),
            "description": info.get("description", ""),
        }
        for name, info in allowed.items()
    ]
    return {
        "db_available": DEFAULT_DB_PATH.exists(),
        "tables": tables,
    }


@app.get("/api/tables/{table_name}")
def preview_table(
    table_name: str,
    limit: int = Query(default=50, ge=1, le=100),
) -> dict[str, Any]:
    """Return a row preview from DuckDB, falling back to real 15-row samples for analytics.*."""
    allowed = _load_allowed_tables()
    if table_name not in allowed:
        raise HTTPException(
            status_code=404,
            detail=f"Table '{table_name}' is not in the allowed semantic layer.",
        )

    if DEFAULT_DB_PATH.exists():
        from analytics_agent.tools import run_sql

        result = run_sql(
            f"SELECT * FROM {table_name} LIMIT {limit}",
            max_rows=limit,
            db_path=DEFAULT_DB_PATH,
        )
        if result.get("ok"):
            count_res = run_sql(
                f"SELECT COUNT(*) AS total_rows FROM {table_name}",
                max_rows=1,
                db_path=DEFAULT_DB_PATH,
            )
            total_rows = (
                int(count_res["rows"][0][0])
                if count_res.get("ok") and count_res.get("rows")
                else None
            )
            return {
                "table": table_name,
                "total_rows": total_rows,
                "limit": limit,
                "is_sample": False,
                "note": None,
                **result,
            }
        live_error = result.get("error") or f"Table '{table_name}' is unavailable."
    else:
        live_error = "data/marketplace.duckdb is not available in this deployment."

    samples = _load_json(ANALYTICS_SAMPLES_PATH) or {}
    sample = samples.get(table_name)
    if isinstance(sample, dict) and isinstance(sample.get("rows"), list):
        sample_rows = sample["rows"]
        return {
            "table": table_name,
            "ok": True,
            "columns": sample.get("columns", []),
            "rows": sample_rows,
            "row_count_returned": len(sample_rows),
            "total_rows": sample.get("total_rows"),
            "limit": len(sample_rows),
            "truncated": True,
            "is_sample": True,
            "note": SAMPLE_FALLBACK_NOTE,
            "error": None,
        }

    return {
        "ok": False,
        "table": table_name,
        "columns": [],
        "rows": [],
        "row_count_returned": 0,
        "total_rows": None,
        "truncated": False,
        "is_sample": False,
        "note": None,
        "error": live_error,
    }


@app.get("/api/threads")
def get_threads() -> dict[str, Any]:
    """Return saved multi-turn session threads with title, turn_count, and updated_at."""
    try:
        from analytics_agent.agent.session_store import list_threads

        threads = list_threads(db_path=DEFAULT_SESSIONS_DB)
        thread_items = _thread_items(db_path=DEFAULT_SESSIONS_DB)
    except Exception:  # noqa: BLE001
        threads = []
        thread_items = []
    return {"threads": threads, "thread_items": thread_items}


@app.get("/api/threads/{thread_id}")
def get_thread(thread_id: str) -> dict[str, Any]:
    """Restore full conversation history for a saved thread, matched to trace JSONs."""
    if not DEFAULT_SESSIONS_DB.exists():
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    try:
        with sqlite3.connect(str(DEFAULT_SESSIONS_DB)) as con:
            rows = con.execute(
                """
                SELECT created_at, question, memo_summary, sql_queries
                FROM session_turns
                WHERE thread_id = ?
                ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read session DB: {exc}") from exc

    if not rows:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    candidates = _load_traces_for_thread(thread_id)
    used_paths: set[Path] = set()
    turns: list[dict[str, Any]] = []

    for created_at, question, memo_summary, sql_json in rows:
        matched = _match_trace_for_turn(str(question), str(created_at), candidates, used_paths)
        if matched is not None:
            path, trace_data = matched
            used_paths.add(path)
            turns.append(_with_charts(trace_data))
            continue

        # Fallback to compact SQLite session row when full trace JSON is absent
        try:
            sql_queries = json.loads(sql_json) if sql_json else []
        except json.JSONDecodeError:
            sql_queries = []
        fallback_tools = [
            {
                "step": idx,
                "tool": "run_sql",
                "args": {"query": q},
                "output": None,
                "latency_ms": None,
            }
            for idx, q in enumerate(sql_queries, start=1)
        ]
        turns.append(
            {
                "timestamp": str(created_at),
                "thread_id": thread_id,
                "title": _short_title(str(question)),
                "question": str(question),
                "assumptions": [],
                "needs_clarification": False,
                "clarifying_question": "",
                "hypotheses": [],
                "tool_log": fallback_tools,
                "chart_paths": [],
                "charts": [],
                "step_count": len(fallback_tools),
                "max_steps": 10,
                "enable_critic": True,
                "critic_rounds": 0,
                "critic_verdict": {},
                "grounding_report": {},
                "final_memo": str(memo_summary or ""),
                "trace_path": None,
                "from_fallback": True,
            }
        )

    from analytics_agent.agent.session_store import get_thread_meta

    meta = get_thread_meta(thread_id, db_path=DEFAULT_SESSIONS_DB)
    display_title = meta["custom_title"] or _short_title(str(rows[0][1]), str(rows[0][2] or ""))
    return {
        "thread_id": thread_id,
        "title": display_title,
        "pinned": bool(meta["pinned"]),
        "turn_count": len(turns),
        "turns": turns,
    }


@app.patch("/api/threads/{thread_id}")
def update_thread(thread_id: str, payload: ThreadUpdateRequest) -> dict[str, Any]:
    """Pin/unpin or rename a saved thread."""
    if not DEFAULT_SESSIONS_DB.exists():
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    with sqlite3.connect(str(DEFAULT_SESSIONS_DB)) as con:
        row = con.execute(
            "SELECT question FROM session_turns WHERE thread_id = ? ORDER BY id ASC LIMIT 1",
            (thread_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    from analytics_agent.agent.session_store import (
        get_thread_meta,
        rename_thread,
        set_thread_pinned,
    )

    if "title" in payload.model_fields_set:
        rename_thread(thread_id, payload.title, db_path=DEFAULT_SESSIONS_DB)
    if payload.pinned is not None:
        set_thread_pinned(thread_id, payload.pinned, db_path=DEFAULT_SESSIONS_DB)

    meta = get_thread_meta(thread_id, db_path=DEFAULT_SESSIONS_DB)
    first_memo = ""
    with sqlite3.connect(str(DEFAULT_SESSIONS_DB)) as con:
        memo_row = con.execute(
            "SELECT memo_summary FROM session_turns WHERE thread_id = ? ORDER BY id ASC LIMIT 1",
            (thread_id,),
        ).fetchone()
        if memo_row:
            first_memo = str(memo_row[0] or "")
    return {
        "thread_id": thread_id,
        "title": meta["custom_title"] or _short_title(str(row[0]), first_memo),
        "pinned": bool(meta["pinned"]),
    }


@app.delete("/api/threads/{thread_id}")
def remove_thread(thread_id: str) -> dict[str, Any]:
    """Delete a saved thread and all of its turns."""
    from analytics_agent.agent.session_store import delete_thread

    removed = delete_thread(thread_id, db_path=DEFAULT_SESSIONS_DB)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    return {"ok": True, "thread_id": thread_id}


@app.get("/api/config")
def get_config() -> dict[str, bool]:
    """Expose non-secret deployment capabilities to the frontend."""
    server_key_present = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return {
        "allow_server_key": ALLOW_SERVER_KEY,
        "has_server_key": bool(ALLOW_SERVER_KEY and server_key_present),
        "has_duckdb": DEFAULT_DB_PATH.exists(),
    }


def _resolve_live_api_key(user_api_key: str | None) -> str:
    """Resolve an in-memory Gemini API key from BYOK header or allowed server env."""
    cleaned = (user_api_key or "").strip()
    if cleaned:
        return cleaned
    if ALLOW_SERVER_KEY:
        server_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if server_key:
            return server_key
    raise HTTPException(status_code=401, detail=BYOK_MISSING_KEY_MSG)


def _check_live_prereqs(user_api_key: str | None) -> str:
    api_key = _resolve_live_api_key(user_api_key)
    if not DEFAULT_DB_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="data/marketplace.duckdb is not available in this deployment.",
        )
    return api_key


def _redact_key(message: str, api_key: str) -> str:
    return message.replace(api_key, "[redacted]") if api_key else message


@app.post("/api/investigate")
def investigate(
    payload: InvestigateRequest,
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
) -> dict[str, Any]:
    """Run a live investigation via the LangGraph agent."""
    api_key = _check_live_prereqs(x_gemini_api_key)
    try:
        from analytics_agent.agent import run_investigation

        result = run_investigation(
            payload.question.strip(),
            max_steps=payload.max_steps,
            thread_id=payload.thread_id.strip() if payload.thread_id else None,
            enable_critic=payload.enable_critic,
            auto_clarify=payload.auto_clarify,
            save_trace=True,
            api_key=api_key,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_redact_key(str(exc), api_key)) from None
    if not result.get("needs_clarification"):
        result["title"] = _persist_auto_title(
            result.get("thread_id"),
            str(result.get("question") or ""),
            str(result.get("final_memo") or ""),
            api_key=api_key,
        )
    return _with_charts(result)


@app.post("/api/investigate/stream")
def investigate_stream(
    payload: InvestigateRequest,
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
) -> StreamingResponse:
    """Stream live LangGraph node updates and tool steps as Server-Sent Events (SSE)."""
    api_key = _check_live_prereqs(x_gemini_api_key)
    question = payload.question.strip()
    thread_id = payload.thread_id.strip() if payload.thread_id else None

    def event_generator() -> Iterator[str]:
        try:
            from analytics_agent.agent import build_graph
            from analytics_agent.agent.graph import make_trace_title
            from analytics_agent.agent.session_store import (
                get_thread_meta,
                load_thread_context,
                rename_thread,
                save_turn,
            )

            prior_context = (
                load_thread_context(thread_id, db_path=DEFAULT_SESSIONS_DB)
                if thread_id
                else ""
            )
            existing_custom_title = (
                get_thread_meta(thread_id, db_path=DEFAULT_SESSIONS_DB).get("custom_title")
                if thread_id
                else None
            )
            should_auto_title = bool(not existing_custom_title and not prior_context)
            early_title: str | None = None
            title_emitted = False

            with ThreadPoolExecutor(max_workers=1) as title_pool:
                title_future = (
                    title_pool.submit(_generate_chat_title, question, "", api_key)
                    if should_auto_title
                    else None
                )

                graph = build_graph(
                    enable_critic=payload.enable_critic,
                    auto_clarify=payload.auto_clarify,
                    api_key=api_key,
                )
                state: dict[str, Any] = {
                    "question": question,
                    "thread_id": thread_id,
                    "prior_context": prior_context,
                    "assumptions": [],
                    "clarifying_question": "",
                    "needs_clarification": False,
                    "hypotheses": [],
                    "messages": [],
                    "tool_log": [],
                    "chart_paths": [],
                    "step_count": 0,
                    "max_steps": payload.max_steps,
                    "critic_verdict": {},
                    "critic_rounds": 0,
                    "max_critic_rounds": 2,
                    "grounding_report": {},
                    "final_memo": "",
                }
                seen_tools = 0

                for chunk in graph.stream(state, stream_mode="updates"):
                    for node_name, update in chunk.items():
                        if isinstance(update, dict):
                            for key, value in update.items():
                                if key != "messages":
                                    state[key] = value
                        tool_log = state.get("tool_log") or []
                        new_tools = tool_log[seen_tools:]
                        seen_tools = len(tool_log)

                        yield _sse_event(
                            {
                                "type": "node",
                                "node": node_name,
                                "step_count": int(state.get("step_count") or 0),
                                "new_tools": new_tools,
                                "hypotheses": state.get("hypotheses") or [],
                                "critic_verdict": state.get("critic_verdict") or {},
                                "assumptions": state.get("assumptions") or [],
                            }
                        )

                        # Emit the generated title ASAP while investigation is still running
                        is_clarify_stop = (
                            not payload.auto_clarify and bool(state.get("needs_clarification"))
                        )
                        if (
                            title_future is not None
                            and not title_emitted
                            and not is_clarify_stop
                            and title_future.done()
                        ):
                            try:
                                early_title = title_future.result(timeout=0.0)
                            except Exception:  # noqa: BLE001
                                early_title = None
                            if early_title:
                                title_emitted = True
                                yield _sse_event({"type": "title", "title": early_title})

                needs_clarification = bool(state.get("needs_clarification", False))
                stopped_for_clarification = (not payload.auto_clarify) and needs_clarification

                if (
                    title_future is not None
                    and not title_emitted
                    and not stopped_for_clarification
                ):
                    try:
                        early_title = title_future.result(timeout=2.5)
                    except Exception:  # noqa: BLE001
                        early_title = None
                    if early_title:
                        title_emitted = True
                        yield _sse_event({"type": "title", "title": early_title})

            if thread_id and not stopped_for_clarification:
                save_turn(
                    thread_id=thread_id,
                    question=question,
                    final_memo=state.get("final_memo", ""),
                    tool_log=state.get("tool_log", []),
                    db_path=DEFAULT_SESSIONS_DB,
                )

            if existing_custom_title:
                smart_title = str(existing_custom_title)
            elif stopped_for_clarification:
                smart_title = make_trace_title(question)
            elif early_title:
                smart_title = early_title
                if thread_id:
                    rename_thread(thread_id, smart_title, db_path=DEFAULT_SESSIONS_DB)
            else:
                smart_title = _persist_auto_title(
                    thread_id,
                    question,
                    str(state.get("final_memo") or ""),
                    api_key=api_key,
                )

            result: dict[str, Any] = {
                "timestamp": datetime.now(UTC).isoformat(),
                "thread_id": thread_id,
                "title": smart_title,
                "question": question,
                "assumptions": state.get("assumptions", []),
                "needs_clarification": needs_clarification,
                "clarifying_question": state.get("clarifying_question", ""),
                "hypotheses": state.get("hypotheses", []),
                "tool_log": state.get("tool_log", []),
                "chart_paths": state.get("chart_paths", []),
                "step_count": state.get("step_count", 0),
                "max_steps": payload.max_steps,
                "enable_critic": payload.enable_critic,
                "auto_clarify": payload.auto_clarify,
                "critic_rounds": state.get("critic_rounds", 0),
                "critic_verdict": state.get("critic_verdict", {}),
                "grounding_report": state.get("grounding_report", {}),
                "final_memo": state.get("final_memo", ""),
                "trace_path": None,
            }

            DEFAULT_TRACES_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
            trace_path = DEFAULT_TRACES_DIR / f"trace_{stamp}.json"
            result["trace_path"] = str(trace_path)
            trace_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

            yield _sse_event({"type": "done", "result": _with_charts(result)})
        except Exception as exc:  # noqa: BLE001 - surface streaming errors cleanly to UI
            yield _sse_event({"type": "error", "error": _redact_key(str(exc), api_key)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
