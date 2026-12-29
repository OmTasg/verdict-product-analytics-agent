"""Deterministic numeric grounding checker for generated executive memos."""

from __future__ import annotations

import math
import re
from typing import Any

# Common statistical thresholds, headings, and small rubric integers that are
# not empirical claims from the database.
IGNORED_NUMBERS: frozenset[float] = frozenset(
    {0.0, 0.05, 0.01, 0.001, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 50.0, 80.0, 95.0, 99.0, 100.0}
)

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_HEADING_PREFIX_RE = re.compile(r"(?m)^\s*#+\s+")
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
_EXP_ID_RE = re.compile(r"\b[a-zA-Z_]+_\d+\b")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)(%?)"
)


def _add_numeric_variants(val: float, out: set[float]) -> None:
    if not math.isfinite(val):
        return
    out.add(val)
    out.add(abs(val))
    out.add(val * 100.0)
    out.add(abs(val) * 100.0)


def _collect_tool_numbers(obj: Any, out: set[float]) -> None:
    """Recursively collect numeric values from tool outputs."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        _add_numeric_variants(float(obj), out)
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in {"step", "latency_ms", "seed", "n_boot"}:
                continue
            _collect_tool_numbers(value, out)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_tool_numbers(item, out)
        return
    if isinstance(obj, str):
        for match in _NUMBER_RE.finditer(obj):
            raw = match.group(1).replace(",", "")
            try:
                _add_numeric_variants(float(raw), out)
            except ValueError:
                continue


def _clean_memo_for_claims(memo: str) -> str:
    """Strip code blocks, SQL literals, dates, versions, and list prefixes."""
    text = _CODE_BLOCK_RE.sub(" ", memo)
    text = _INLINE_CODE_RE.sub(" ", text)
    text = _ISO_DATE_RE.sub(" ", text)
    text = _VERSION_RE.sub(" ", text)
    text = _EXP_ID_RE.sub(" ", text)
    text = _YEAR_RE.sub(" ", text)
    text = _HEADING_PREFIX_RE.sub("", text)
    text = _LIST_PREFIX_RE.sub("", text)
    return text


def _is_grounded(value: float, is_pct: bool, reference: set[float], tol: float) -> bool:
    candidates = [value, abs(value)]
    if is_pct:
        candidates.extend([value / 100.0, abs(value) / 100.0])
    for cand in candidates:
        if any(abs(cand - ref) <= tol for ref in reference):
            return True
    return False


def check_memo_grounding(
    memo: str,
    tool_log: list[dict[str, Any]],
    *,
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """Verify that numeric claims in `memo` match numbers observed in `tool_log`.

    Pure Python (zero LLM calls). Returns:
      {ok, grounded_count, ungrounded_numbers, grounding_rate}
    """
    reference_numbers: set[float] = set()
    for entry in tool_log:
        if isinstance(entry, dict) and "output" in entry:
            _collect_tool_numbers(entry["output"], reference_numbers)

    cleaned = _clean_memo_for_claims(memo)
    grounded_count = 0
    ungrounded: list[str] = []
    seen_claims: set[str] = set()

    for match in _NUMBER_RE.finditer(cleaned):
        raw_num = match.group(1)
        pct_sign = match.group(2)
        is_pct = pct_sign == "%"
        token = f"{raw_num}{pct_sign}"

        try:
            value = float(raw_num.replace(",", ""))
        except ValueError:
            continue

        is_decimal = "." in raw_num
        abs_val = abs(value)
        if not (is_pct or is_decimal or abs_val >= 100.0):
            continue
        if abs_val in IGNORED_NUMBERS:
            continue
        if token in seen_claims:
            continue
        seen_claims.add(token)

        if _is_grounded(value, is_pct, reference_numbers, tolerance):
            grounded_count += 1
        else:
            ungrounded.append(token)

    total = grounded_count + len(ungrounded)
    grounding_rate = round(grounded_count / total, 4) if total > 0 else 1.0
    return {
        "ok": len(ungrounded) == 0,
        "grounded_count": grounded_count,
        "ungrounded_numbers": ungrounded,
        "grounding_rate": grounding_rate,
    }
