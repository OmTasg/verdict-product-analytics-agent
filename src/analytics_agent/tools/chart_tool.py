"""Matplotlib chart generation tool for the product analytics agent."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SUPPORTED_CHART_TYPES: tuple[str, ...] = ("bar", "line", "horizontal_bar")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:60] or "chart"


def plot_chart(
    chart_type: str,
    labels: list[str],
    values: list[float],
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    filename: str = "",
) -> dict[str, Any]:
    """Render and save a PNG chart (`bar`, `line`, or `horizontal_bar`) to outputs/charts/.

    Returns a JSON-serializable dict with `{ok, chart_path, error}`.
    """
    ctype = chart_type.strip().lower()
    if ctype not in SUPPORTED_CHART_TYPES:
        allowed = ", ".join(SUPPORTED_CHART_TYPES)
        return {
            "ok": False,
            "chart_path": None,
            "error": f"Unsupported chart_type '{chart_type}'. Choose one of: {allowed}.",
        }
    if not labels or not values:
        return {
            "ok": False,
            "chart_path": None,
            "error": "labels and values must be non-empty.",
        }
    if len(labels) != len(values):
        return {
            "ok": False,
            "chart_path": None,
            "error": f"labels ({len(labels)}) and values ({len(values)}) must have equal length.",
        }

    try:
        numeric_values = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "chart_path": None,
            "error": f"values must be numeric: {exc}",
        }
    if not all(math.isfinite(v) for v in numeric_values):
        return {
            "ok": False,
            "chart_path": None,
            "error": "values must contain only finite numbers.",
        }

    DEFAULT_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    if filename.strip():
        safe_stem = _slugify(Path(filename).stem)
        out_path = DEFAULT_CHARTS_DIR / f"{safe_stem}.png"
    else:
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        out_path = DEFAULT_CHARTS_DIR / f"{_slugify(title)}_{ts}.png"

    fig, ax = plt.subplots(figsize=(9, 5))
    try:
        str_labels = [str(lbl) for lbl in labels]
        if ctype == "bar":
            ax.bar(str_labels, numeric_values, color="#2563eb")
            if len(str_labels) > 6:
                ax.tick_params(axis="x", rotation=30)
        elif ctype == "horizontal_bar":
            ax.barh(str_labels, numeric_values, color="#2563eb")
            ax.invert_yaxis()
        else:
            ax.plot(str_labels, numeric_values, marker="o", linewidth=2, color="#2563eb")
            if len(str_labels) > 6:
                ax.tick_params(axis="x", rotation=30)

        ax.set_title(title, fontsize=12, fontweight="bold")
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.grid(axis="x" if ctype == "horizontal_bar" else "y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)

    return {
        "ok": True,
        "chart_path": str(out_path),
        "error": None,
    }
