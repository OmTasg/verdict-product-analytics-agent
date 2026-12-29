"""Lightweight multi-turn SQLite session memory using built-in sqlite3."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SESSIONS_DB = PROJECT_ROOT / "outputs" / "sessions.db"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS session_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    memo_summary TEXT NOT NULL,
    sql_queries TEXT NOT NULL
);
"""

_CREATE_META_SQL = """
CREATE TABLE IF NOT EXISTS thread_meta (
    thread_id TEXT PRIMARY KEY,
    custom_title TEXT,
    pinned INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute(_CREATE_TABLE_SQL)
    con.execute(_CREATE_META_SQL)
    cols = {row[1] for row in con.execute("PRAGMA table_info(thread_meta)").fetchall()}
    if "updated_at" not in cols:
        con.execute("ALTER TABLE thread_meta ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")
    return con


def save_turn(
    thread_id: str,
    question: str,
    final_memo: str,
    tool_log: list[dict[str, Any]],
    db_path: Path = DEFAULT_SESSIONS_DB,
) -> None:
    """Persist a completed investigation turn into SQLite."""
    memo_summary = final_memo.strip()[:1200]
    sql_queries: list[str] = []
    for entry in tool_log:
        if str(entry.get("tool", "")) == "run_sql":
            query = str((entry.get("args") or {}).get("query", "")).strip()
            if query:
                sql_queries.append(query)
        if len(sql_queries) >= 8:
            break

    created_at = datetime.now(UTC).isoformat()
    with _connect(db_path) as con:
        con.execute(
            """
            INSERT INTO session_turns (thread_id, created_at, question, memo_summary, sql_queries)
            VALUES (?, ?, ?, ?, ?)
            """,
            (thread_id, created_at, question, memo_summary, json.dumps(sql_queries)),
        )


def load_thread_context(
    thread_id: str,
    max_turns: int = 3,
    db_path: Path = DEFAULT_SESSIONS_DB,
) -> str:
    """Load the last `max_turns` turns in chronological order as compact prompt context."""
    if not db_path.exists() or max_turns <= 0:
        return ""

    with sqlite3.connect(str(db_path)) as con:
        con.execute(_CREATE_TABLE_SQL)
        rows = con.execute(
            """
            SELECT created_at, question, memo_summary, sql_queries
            FROM session_turns
            WHERE thread_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (thread_id, max_turns),
        ).fetchall()

    if not rows:
        return ""

    rows.reverse()
    blocks: list[str] = []
    for idx, (created_at, question, memo_summary, sql_json) in enumerate(rows, start=1):
        queries = json.loads(sql_json) if sql_json else []
        sql_block = ""
        if queries:
            sql_block = "\n  SQL run:\n" + "\n".join(f"    - {q}" for q in queries)
        blocks.append(
            f"[Turn {idx} @ {created_at}]\n"
            f"  Question: {question}\n"
            f"  Memo summary: {memo_summary}"
            f"{sql_block}"
        )
    return "\n\n".join(blocks)


def list_threads(db_path: Path = DEFAULT_SESSIONS_DB) -> list[str]:
    """Return distinct thread IDs ordered by most recently updated."""
    if not db_path.exists():
        return []

    with sqlite3.connect(str(db_path)) as con:
        con.execute(_CREATE_TABLE_SQL)
        rows = con.execute(
            """
            SELECT thread_id
            FROM session_turns
            GROUP BY thread_id
            ORDER BY MAX(id) DESC
            """
        ).fetchall()
    return [r[0] for r in rows]


def get_thread_meta(
    thread_id: str,
    db_path: Path = DEFAULT_SESSIONS_DB,
) -> dict[str, Any]:
    """Return custom title and pinned status for a thread."""
    if not db_path.exists():
        return {"custom_title": None, "pinned": False}
    with _connect(db_path) as con:
        row = con.execute(
            "SELECT custom_title, pinned FROM thread_meta WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    if not row:
        return {"custom_title": None, "pinned": False}
    return {"custom_title": row[0], "pinned": bool(row[1])}


def set_thread_pinned(
    thread_id: str,
    pinned: bool,
    db_path: Path = DEFAULT_SESSIONS_DB,
) -> None:
    """Pin or unpin a saved thread."""
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as con:
        con.execute(
            """
            INSERT INTO thread_meta (thread_id, custom_title, pinned, updated_at)
            VALUES (?, NULL, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                pinned = excluded.pinned,
                updated_at = excluded.updated_at
            """,
            (thread_id, 1 if pinned else 0, now),
        )


def rename_thread(
    thread_id: str,
    title: str | None,
    db_path: Path = DEFAULT_SESSIONS_DB,
) -> None:
    """Set or clear a custom display title for a saved thread."""
    cleaned = title.strip()[:80] if title and title.strip() else None
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as con:
        con.execute(
            """
            INSERT INTO thread_meta (thread_id, custom_title, pinned, updated_at)
            VALUES (?, ?, 0, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                custom_title = excluded.custom_title,
                updated_at = excluded.updated_at
            """,
            (thread_id, cleaned, now),
        )


def delete_thread(
    thread_id: str,
    db_path: Path = DEFAULT_SESSIONS_DB,
) -> bool:
    """Delete all turns and metadata for a thread; return True if any rows were removed."""
    if not db_path.exists():
        return False
    with _connect(db_path) as con:
        cur_turns = con.execute("DELETE FROM session_turns WHERE thread_id = ?", (thread_id,))
        cur_meta = con.execute("DELETE FROM thread_meta WHERE thread_id = ?", (thread_id,))
    return (cur_turns.rowcount > 0) or (cur_meta.rowcount > 0)
