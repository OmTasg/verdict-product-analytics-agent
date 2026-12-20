"""Read-only DuckDB SQL tool and semantic-layer helpers for the analytics agent."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "marketplace.duckdb"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "config" / "metrics.yaml"

ALLOWED_START_KEYWORDS: tuple[str, ...] = ("SELECT", "WITH", "EXPLAIN", "DESCRIBE")
BLOCKED_KEYWORDS: tuple[str, ...] = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "CREATE",
    "ATTACH",
    "COPY",
    "EXPORT",
    "PRAGMA",
)
BLOCKED_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(BLOCKED_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def _strip_comments_and_strings(sql: str, *, strip_strings: bool) -> str:
    """Remove SQL comments (-- and /* */), and optionally single-quoted literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        # Single-quoted string literal (handles '' escapes)
        if ch == "'":
            if not strip_strings:
                out.append(ch)
            i += 1
            while i < n:
                if sql[i] == "'" and i + 1 < n and sql[i + 1] == "'":
                    if not strip_strings:
                        out.append("''")
                    i += 2
                    continue
                if sql[i] == "'":
                    if not strip_strings:
                        out.append("'")
                    i += 1
                    break
                if not strip_strings:
                    out.append(sql[i])
                i += 1
            if strip_strings:
                out.append(" ")
            continue

        # Single-line comment
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue

        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def validate_readonly_sql(query: str) -> tuple[bool, str | None]:
    """Validate that a SQL string is a single read-only query.

    Returns (True, None) when safe, or (False, reason) when rejected.
    """
    if not isinstance(query, str) or not query.strip():
        return False, "Query must be a non-empty SQL string."

    cleaned = _strip_comments_and_strings(query, strip_strings=False).strip()
    if not cleaned:
        return False, "Query is empty after stripping comments."

    # Allow a single optional trailing semicolon, reject any embedded semicolons.
    scan_text = _strip_comments_and_strings(query, strip_strings=True).strip()
    if scan_text.endswith(";"):
        scan_text = scan_text[:-1].strip()
    if ";" in scan_text:
        return False, "Multi-statement queries are not allowed."

    tokens = scan_text.split()
    if not tokens:
        return False, "Query is empty after stripping comments."

    first_word = tokens[0].upper()
    if first_word not in ALLOWED_START_KEYWORDS:
        allowed = ", ".join(ALLOWED_START_KEYWORDS)
        return False, f"Query must start with one of: {allowed} (got '{first_word}')."

    match = BLOCKED_KEYWORD_RE.search(scan_text)
    if match:
        return False, f"Blocked write/admin keyword detected: '{match.group(0).upper()}'."

    return True, None


def _json_safe(value: Any) -> Any:
    """Convert DuckDB cell values to JSON-serializable Python types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def get_schema(
    *,
    include_raw: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
) -> str:
    """Return a compact schema summary of analytics.* and experiments.* tables/views."""
    schemas = ("analytics", "experiments", "raw") if include_raw else ("analytics", "experiments")
    placeholders = ", ".join(f"'{s}'" for s in schemas)

    with duckdb.connect(str(db_path), read_only=True) as con:
        tables = con.execute(
            f"""
            SELECT table_schema, table_name, table_type
            FROM information_schema.tables
            WHERE table_schema IN ({placeholders})
            ORDER BY table_schema, table_name
            """
        ).fetchall()

        lines: list[str] = []
        for schema_name, table_name, table_type in tables:
            cols = con.execute(f"PRAGMA table_info('{schema_name}.{table_name}')").fetchall()
            col_summary = ", ".join(f"{col[1]} ({col[2]})" for col in cols)
            kind = "VIEW" if "VIEW" in table_type.upper() else "TABLE"
            lines.append(f"{schema_name}.{table_name} [{kind}]: {col_summary}")
    return "\n".join(lines)


def get_metric_def(
    metric_name: str,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Look up a metric definition from config/metrics.yaml."""
    data = yaml.safe_load(metrics_path.read_text(encoding="utf-8"))
    metrics: dict[str, Any] = data.get("metrics", {})
    key = metric_name.strip()
    if key in metrics:
        return {
            "ok": True,
            "metric": key,
            "definition": metrics[key],
        }
    return {
        "ok": False,
        "error": f"Unknown metric '{key}'.",
        "available_metrics": sorted(metrics.keys()),
    }


def run_sql(
    query: str,
    max_rows: int = 30,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query against DuckDB and return JSON-safe results."""
    is_valid, reason = validate_readonly_sql(query)
    if not is_valid:
        return {
            "ok": False,
            "columns": [],
            "rows": [],
            "row_count_returned": 0,
            "truncated": False,
            "error": reason,
        }

    limit = max(1, int(max_rows))
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            cursor = con.execute(query)
            description = cursor.description or []
            columns = [desc[0] for desc in description]
            fetched = cursor.fetchmany(limit + 1)
    except duckdb.Error as exc:
        return {
            "ok": False,
            "columns": [],
            "rows": [],
            "row_count_returned": 0,
            "truncated": False,
            "error": str(exc),
        }

    truncated = len(fetched) > limit
    rows = [
        [_json_safe(cell) for cell in row]
        for row in fetched[:limit]
    ]
    return {
        "ok": True,
        "columns": columns,
        "rows": rows,
        "row_count_returned": len(rows),
        "truncated": truncated,
        "error": None,
    }
