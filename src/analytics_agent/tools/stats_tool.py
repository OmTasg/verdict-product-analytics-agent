"""Deterministic statistical and product-analytics tools (pure Python/SciPy/NumPy)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def _err(message: str) -> dict[str, Any]:
    """Return a consistent structured error payload."""
    return {"ok": False, "error": message}


def check_srm(
    control_n: int,
    treatment_n: int,
    expected_control_share: float = 0.5,
    alpha: float = 0.001,
) -> dict[str, Any]:
    """Run a chi-squared goodness-of-fit test for Sample Ratio Mismatch (SRM).

    Use this before trusting any A/B experiment conversion lift. Flags an SRM
    when the observed control/treatment split diverges from the expected split
    with p_value < alpha (default 0.001).
    """
    if control_n < 0 or treatment_n < 0:
        return _err("Sample counts must be non-negative.")
    total = control_n + treatment_n
    if total == 0:
        return _err("Total sample size must be greater than zero.")
    if not (0.0 < expected_control_share < 1.0):
        return _err("expected_control_share must be strictly between 0 and 1.")
    if not (0.0 < alpha < 1.0):
        return _err("alpha must be strictly between 0 and 1.")

    expected_control_n = total * expected_control_share
    expected_treatment_n = total * (1.0 - expected_control_share)
    chi2_stat, p_value = stats.chisquare(
        f_obs=[control_n, treatment_n],
        f_exp=[expected_control_n, expected_treatment_n],
    )
    srm_detected = bool(p_value < alpha)
    ctrl_share = control_n / total
    trt_share = treatment_n / total

    interpretation = (
        f"SRM DETECTED (p={p_value:.3e} < {alpha}): observed split is "
        f"{ctrl_share:.2%} control / {trt_share:.2%} treatment vs expected "
        f"{expected_control_share:.2%} / {1.0 - expected_control_share:.2%}. "
        "Do NOT trust headline experiment lift; investigate randomization/logging."
        if srm_detected
        else (
            f"No SRM detected (p={p_value:.4f} >= {alpha}): observed split "
            f"{ctrl_share:.2%} / {trt_share:.2%} is consistent with expected ratio."
        )
    )

    return {
        "ok": True,
        "observed_control_n": int(control_n),
        "observed_treatment_n": int(treatment_n),
        "expected_control_n": round(float(expected_control_n), 2),
        "expected_treatment_n": round(float(expected_treatment_n), 2),
        "observed_control_share": round(float(ctrl_share), 4),
        "observed_treatment_share": round(float(trt_share), 4),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "srm_detected": srm_detected,
        "interpretation": interpretation,
    }


def two_proportion_ztest(
    control_conv: int,
    control_n: int,
    treatment_conv: int,
    treatment_n: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run a two-sided pooled two-proportion z-test for conversion rate comparisons.

    Returns rates, absolute difference in percentage points (pp), relative lift (%),
    95% confidence interval for the absolute difference (pp), z-statistic, p-value,
    and whether the difference is statistically significant at the given alpha.
    """
    if control_n <= 0 or treatment_n <= 0:
        return _err("Sample sizes control_n and treatment_n must be positive.")
    if control_conv < 0 or treatment_conv < 0:
        return _err("Conversion counts must be non-negative.")
    if control_conv > control_n or treatment_conv > treatment_n:
        return _err("Conversion counts cannot exceed sample sizes.")
    if not (0.0 < alpha < 1.0):
        return _err("alpha must be strictly between 0 and 1.")

    p_c = control_conv / control_n
    p_t = treatment_conv / treatment_n
    diff = p_t - p_c

    p_pool = (control_conv + treatment_conv) / (control_n + treatment_n)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / control_n + 1.0 / treatment_n))
    if se_pool == 0.0:
        z_stat = 0.0
        p_value = 1.0
    else:
        z_stat = diff / se_pool
        p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    se_unpooled = math.sqrt(
        (p_c * (1.0 - p_c) / control_n) + (p_t * (1.0 - p_t) / treatment_n)
    )
    z_crit = float(stats.norm.ppf(0.975))
    ci_low_pp = (diff - z_crit * se_unpooled) * 100.0
    ci_high_pp = (diff + z_crit * se_unpooled) * 100.0
    rel_lift_pct = (diff / p_c * 100.0) if p_c > 0.0 else None

    return {
        "ok": True,
        "control_rate": round(float(p_c), 6),
        "treatment_rate": round(float(p_t), 6),
        "abs_diff_pp": round(float(diff * 100.0), 4),
        "rel_lift_pct": round(float(rel_lift_pct), 2) if rel_lift_pct is not None else None,
        "ci_95_abs_diff_pp": [round(float(ci_low_pp), 4), round(float(ci_high_pp), 4)],
        "z_stat": round(float(z_stat), 4),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "significant": bool(p_value < alpha),
    }


def bootstrap_diff_ci(
    control_values: list[float],
    treatment_values: list[float],
    n_boot: int = 2000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compute a deterministic bootstrap CI for the difference in means (treatment - control).

    Best suited for skewed continuous metrics such as order_value, revenue, or delivery_days.
    """
    if not control_values or not treatment_values:
        return _err("control_values and treatment_values must be non-empty.")
    if n_boot < 100:
        return _err("n_boot must be at least 100.")
    if not (0.0 < ci < 1.0):
        return _err("ci must be strictly between 0 and 1.")

    ctrl = np.asarray(control_values, dtype=float)
    trt = np.asarray(treatment_values, dtype=float)
    if not (np.all(np.isfinite(ctrl)) and np.all(np.isfinite(trt))):
        return _err("Input arrays must contain only finite numeric values.")

    rng = np.random.default_rng(seed)
    ctrl_means = rng.choice(ctrl, size=(n_boot, ctrl.size), replace=True).mean(axis=1)
    trt_means = rng.choice(trt, size=(n_boot, trt.size), replace=True).mean(axis=1)
    diffs = trt_means - ctrl_means

    alpha = 1.0 - ci
    low, high = np.percentile(diffs, [alpha / 2.0 * 100.0, (1.0 - alpha / 2.0) * 100.0])
    obs_diff = float(trt.mean() - ctrl.mean())

    return {
        "ok": True,
        "control_mean": round(float(ctrl.mean()), 4),
        "treatment_mean": round(float(trt.mean()), 4),
        "mean_diff": round(obs_diff, 4),
        "ci_level": float(ci),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "significant": bool(low > 0.0 or high < 0.0),
    }


def mann_whitney_test(
    control_values: list[float],
    treatment_values: list[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run a two-sided Mann-Whitney U test for non-parametric group comparisons.

    Best suited for ordinal or skewed metrics such as review_score or delivery_days.
    """
    if not control_values or not treatment_values:
        return _err("control_values and treatment_values must be non-empty.")
    if not (0.0 < alpha < 1.0):
        return _err("alpha must be strictly between 0 and 1.")

    ctrl = np.asarray(control_values, dtype=float)
    trt = np.asarray(treatment_values, dtype=float)
    if not (np.all(np.isfinite(ctrl)) and np.all(np.isfinite(trt))):
        return _err("Input arrays must contain only finite numeric values.")

    u_stat, p_value = stats.mannwhitneyu(ctrl, trt, alternative="two-sided")
    ctrl_med = float(np.median(ctrl))
    trt_med = float(np.median(trt))

    return {
        "ok": True,
        "control_median": round(ctrl_med, 4),
        "treatment_median": round(trt_med, 4),
        "median_diff": round(trt_med - ctrl_med, 4),
        "u_stat": round(float(u_stat), 4),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "significant": bool(p_value < alpha),
    }


def pareto_breakdown(
    items: list[dict[str, Any]],
    label_key: str,
    value_key: str,
    top_n: int = 10,
) -> dict[str, Any]:
    """Rank contributors descending and compute Pareto share / cumulative share.

    Identifies how many top items are required to explain at least 80% of the total.
    """
    if not items:
        return _err("items must be a non-empty list of dicts.")
    if top_n < 1:
        return _err("top_n must be at least 1.")

    cleaned: list[tuple[str, float]] = []
    for row in items:
        if label_key not in row or value_key not in row:
            return _err(f"Every item must contain '{label_key}' and '{value_key}'.")
        val = float(row[value_key])
        if not math.isfinite(val) or val < 0.0:
            return _err(f"Values for '{value_key}' must be finite and non-negative.")
        cleaned.append((str(row[label_key]), val))

    total = sum(v for _, v in cleaned)
    if total <= 0.0:
        return _err(f"Total sum of '{value_key}' must be greater than zero.")

    cleaned.sort(key=lambda pair: pair[1], reverse=True)
    breakdown: list[dict[str, Any]] = []
    cumulative = 0.0
    items_for_80_pct: int | None = None

    for rank, (label, val) in enumerate(cleaned, start=1):
        share_pct = (val / total) * 100.0
        cumulative += share_pct
        if items_for_80_pct is None and cumulative >= 80.0:
            items_for_80_pct = rank
        if rank <= top_n:
            breakdown.append(
                {
                    "rank": rank,
                    "label": label,
                    "value": round(val, 4),
                    "share_pct": round(share_pct, 2),
                    "cumulative_share_pct": round(cumulative, 2),
                }
            )

    return {
        "ok": True,
        "total_value": round(total, 4),
        "total_items": len(cleaned),
        "items_for_80_pct": items_for_80_pct,
        "top_items": breakdown,
    }


def pre_post_did(
    pre_ctrl: float,
    post_ctrl: float,
    pre_trt: float,
    post_trt: float,
) -> dict[str, Any]:
    """Calculate a simple Difference-in-Differences (DiD) estimate.

    Computes (post_trt - pre_trt) - (post_ctrl - pre_ctrl) to separate treatment
    change from broader background trend shifts.
    """
    vals = (pre_ctrl, post_ctrl, pre_trt, post_trt)
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals):
        return _err("All pre/post inputs must be finite numbers.")

    control_delta = float(post_ctrl) - float(pre_ctrl)
    treatment_delta = float(post_trt) - float(pre_trt)
    did_estimate = treatment_delta - control_delta

    summary = (
        f"Control changed by {control_delta:+.4f}, treatment changed by "
        f"{treatment_delta:+.4f}, yielding a DiD estimate of {did_estimate:+.4f}."
    )

    return {
        "ok": True,
        "pre_ctrl": round(float(pre_ctrl), 4),
        "post_ctrl": round(float(post_ctrl), 4),
        "pre_trt": round(float(pre_trt), 4),
        "post_trt": round(float(post_trt), 4),
        "control_delta": round(control_delta, 4),
        "treatment_delta": round(treatment_delta, 4),
        "did_estimate": round(did_estimate, 4),
        "summary": summary,
    }
