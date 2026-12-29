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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from analytics_agent.agent import build_graph, run_investigation
from analytics_agent.agent.graph import DEFAULT_TRACES_DIR, make_trace_title
from analytics_agent.agent.session_store import (
    DEFAULT_SESSIONS_DB,
    delete_thread,
    get_thread_meta,
    list_threads,
    load_thread_context,
    rename_thread,
    save_turn,
    set_thread_pinned,
)
from analytics_agent.tools import DEFAULT_DB_PATH, DEFAULT_METRICS_PATH, run_sql

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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

CRITIC_ON_REPORT = "eval_20261227_174233.json"
CRITIC_OFF_REPORT = "eval_20261227_174850.json"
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
        "is", "are", "was", "were", "be", "been", "do", "does", "did",
        "should", "can", "could", "would", "will", "about", "what", "which",
        "why", "how", "who", "when", "where", "most", "for", "of", "in",
        "on", "to", "at", "by", "from", "with", "and", "or", "that", "this",
        "olist", "store", "tell", "give", "show", "check", "analyze",
        "evaluate", "investigate", "accounts", "tested", "pressing", "present",
        "important", "new", "focus", "drive", "placed", "more", "than", "very",
        "launch", "ship", "recommend", "please", "find", "explain", "saw",
    }
)


def _short_title(question: str, max_chars: int = 26) -> str:
    """Produce a punchy 2-4 word Title Case label (max 26 chars)."""
    first_line = (question or "").strip().splitlines()[0] if (question or "").strip() else ""
    low = first_line.lower()

    # Smart crisp labels for well-known scenarios & common phrasing
    if "exp_checkout_srm" in low:
        return "Checkout SRM Check"
    if "exp_novelty_decay" in low:
        return "Novelty Decay"
    if "exp_simpsons_paradox" in low:
        return "Simpson's Paradox"
    if "exp_guardrail_regression" in low:
        return "Guardrail Regression"
    if "exp_null_result" in low:
        return "Null Result Test"
    if "4.2.0" in low or ("ios" in low and "checkout" in low):
        return "iOS 4.2.0 Bug"
    if "time of day" in low and "cancel" in low:
        return "Canceled Orders by Time"
    if "late" in low and "state" in low:
        return "Late Delivery States"
    if "repeat" in low and ("buyer" in low or "customer" in low):
        return "Repeat Buyer Rate"
    if "aov" in low or "delivered revenue" in low:
        return "Delivered Revenue & AOV"
    if "may 2018" in low and "ticket" in low:
        return "May 2018 Ticket Spike"
    if "promo_scraper" in low or "bot" in low or "mid-june" in low:
        return "Bot Traffic Spike"
    if "unhappy" in low:
        return "Unhappy Customers"

    cleaned = re.sub(r"[?!.,:;\"'~()]+", " ", first_line)
    tokens = [
        w for w in cleaned.split()
        if w and w.lower() not in _SHORT_TITLE_STOPWORDS and not re.match(r"^\d+%$", w)
    ]
    if not tokens:
        return make_trace_title(question, max_chars=max_chars)

    words = tokens[:4]
    formatted: list[str] = []
    for w in words:
        if "_" in w or any(ch.isdigit() for ch in w) or w.isupper():
            formatted.append(w)
        else:
            formatted.append(w[:1].upper() + w[1:])
    title = " ".join(formatted)
    if len(title) > max_chars:
        trimmed = title[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;-")
        title = f"{trimmed or title[: max_chars - 1]}…"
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


def _compute_ablation_metrics(report: dict[str, Any]) -> dict[str, float]:
    rows: list[dict[str, Any]] = list(report.get("results") or [])
    if not rows:
        return {"pass_rate": 0.0, "avg_grounding": 0.0, "avg_steps": 0.0, "avg_latency": 0.0}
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
    title = _short_title(str(data.get("question") or ""))
    return {**data, "title": title, "charts": _chart_urls(data)}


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
                else _short_title(str(q))
            ),
            "pinned": bool(pinned),
            "turn_count": int(turn_count),
            "updated_at": str(updated_at),
        }
        for tid, q, turn_count, updated_at, custom_title, pinned in rows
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
            data = _load_json(path)
            if not data:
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
    """List saved eval reports and return the Critic ON vs OFF ablation summary."""
    reports: list[dict[str, Any]] = []
    if EVAL_RESULTS_DIR.exists():
        for path in sorted(EVAL_RESULTS_DIR.glob("eval_*.json"), reverse=True):
            data = _load_json(path)
            if data is None:
                continue
            reports.append({"filename": path.name, **data})

    on_report = _load_json(EVAL_RESULTS_DIR / CRITIC_ON_REPORT)
    off_report = _load_json(EVAL_RESULTS_DIR / CRITIC_OFF_REPORT)
    ablation: dict[str, Any] | None = None
    if on_report and off_report:
        ablation = {
            "critic_on_file": CRITIC_ON_REPORT,
            "critic_off_file": CRITIC_OFF_REPORT,
            "critic_on": _compute_ablation_metrics(on_report),
            "critic_off": _compute_ablation_metrics(off_report),
        }

    return {"reports": reports, "ablation": ablation}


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
                "title": make_trace_title(str(question)),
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

    meta = get_thread_meta(thread_id, db_path=DEFAULT_SESSIONS_DB)
    display_title = meta["custom_title"] or _short_title(str(rows[0][1]))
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

    if "title" in payload.model_fields_set:
        rename_thread(thread_id, payload.title, db_path=DEFAULT_SESSIONS_DB)
    if payload.pinned is not None:
        set_thread_pinned(thread_id, payload.pinned, db_path=DEFAULT_SESSIONS_DB)

    meta = get_thread_meta(thread_id, db_path=DEFAULT_SESSIONS_DB)
    return {
        "thread_id": thread_id,
        "title": meta["custom_title"] or _short_title(str(row[0])),
        "pinned": bool(meta["pinned"]),
    }


@app.delete("/api/threads/{thread_id}")
def remove_thread(thread_id: str) -> dict[str, Any]:
    """Delete a saved thread and all of its turns."""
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
            prior_context = (
                load_thread_context(thread_id, db_path=DEFAULT_SESSIONS_DB)
                if thread_id
                else ""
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

            needs_clarification = bool(state.get("needs_clarification", False))
            stopped_for_clarification = (not payload.auto_clarify) and needs_clarification
            if thread_id and not stopped_for_clarification:
                save_turn(
                    thread_id=thread_id,
                    question=question,
                    final_memo=state.get("final_memo", ""),
                    tool_log=state.get("tool_log", []),
                    db_path=DEFAULT_SESSIONS_DB,
                )

            result: dict[str, Any] = {
                "timestamp": datetime.now(UTC).isoformat(),
                "thread_id": thread_id,
                "title": make_trace_title(question),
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
