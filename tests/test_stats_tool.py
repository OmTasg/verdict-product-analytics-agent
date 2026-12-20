"""Pure unit tests for deterministic statistical and product-analytics tools."""

from __future__ import annotations

import pytest

from analytics_agent.tools import (
    bootstrap_diff_ci,
    check_srm,
    mann_whitney_test,
    pareto_breakdown,
    pre_post_did,
    two_proportion_ztest,
)


def test_check_srm_flags_mismatch_and_passes_balanced() -> None:
    mismatch = check_srm(2837, 3163)
    assert mismatch["ok"] is True
    assert mismatch["srm_detected"] is True
    assert mismatch["p_value"] < 0.001
    assert "SRM DETECTED" in mismatch["interpretation"]

    balanced = check_srm(3000, 3000)
    assert balanced["ok"] is True
    assert balanced["srm_detected"] is False
    assert balanced["p_value"] == pytest.approx(1.0)
    assert balanced["chi2_stat"] == pytest.approx(0.0)


def test_check_srm_invalid_inputs() -> None:
    assert check_srm(-1, 100)["ok"] is False
    assert check_srm(0, 0)["ok"] is False
    assert check_srm(100, 100, expected_control_share=1.0)["ok"] is False


def test_two_proportion_ztest_clear_lift_and_null() -> None:
    lift = two_proportion_ztest(100, 1000, 150, 1000)
    assert lift["ok"] is True
    assert lift["significant"] is True
    assert lift["abs_diff_pp"] == pytest.approx(5.0)
    assert lift["rel_lift_pct"] == pytest.approx(50.0)
    assert lift["p_value"] < 0.001

    null_res = two_proportion_ztest(377, 3000, 369, 3000)
    assert null_res["ok"] is True
    assert null_res["significant"] is False
    assert null_res["p_value"] > 0.7


def test_two_proportion_ztest_invalid_inputs() -> None:
    assert two_proportion_ztest(10, 0, 5, 10)["ok"] is False
    assert two_proportion_ztest(12, 10, 5, 10)["ok"] is False


def test_bootstrap_diff_ci_deterministic_and_captures_true_diff() -> None:
    control = [10.0, 11.0, 9.0, 10.5, 9.5, 10.2, 9.8, 10.0]
    treatment = [15.0, 16.0, 14.0, 15.5, 14.5, 15.2, 14.8, 15.0]

    r1 = bootstrap_diff_ci(control, treatment, n_boot=500, seed=42)
    r2 = bootstrap_diff_ci(control, treatment, n_boot=500, seed=42)
    assert r1 == r2
    assert r1["ok"] is True
    assert r1["significant"] is True
    assert r1["ci_low"] <= 5.0 <= r1["ci_high"]
    assert r1["mean_diff"] == pytest.approx(5.0)


def test_mann_whitney_test_shifted_and_empty_input() -> None:
    ctrl = [1.0, 2.0, 2.0, 3.0, 2.0, 1.0, 3.0, 2.0]
    trt = [4.0, 5.0, 5.0, 4.0, 5.0, 4.0, 5.0, 4.0]

    res = mann_whitney_test(ctrl, trt)
    assert res["ok"] is True
    assert res["significant"] is True
    assert res["treatment_median"] > res["control_median"]
    assert res["p_value"] < 0.01

    bad = mann_whitney_test([], trt)
    assert bad["ok"] is False
    assert bad["error"]


def test_pareto_breakdown_shares_and_80_pct_count() -> None:
    items = [
        {"state": "SP", "tickets": 50},
        {"state": "RJ", "tickets": 35},
        {"state": "MG", "tickets": 10},
        {"state": "RS", "tickets": 5},
    ]
    res = pareto_breakdown(items, label_key="state", value_key="tickets", top_n=3)
    assert res["ok"] is True
    assert res["total_value"] == pytest.approx(100.0)
    assert res["total_items"] == 4
    assert res["items_for_80_pct"] == 2
    assert len(res["top_items"]) == 3
    assert res["top_items"][0]["label"] == "SP"
    assert res["top_items"][0]["share_pct"] == pytest.approx(50.0)
    assert res["top_items"][1]["cumulative_share_pct"] == pytest.approx(85.0)

    assert pareto_breakdown([], "state", "tickets")["ok"] is False


def test_pre_post_did_exact_arithmetic() -> None:
    res = pre_post_did(pre_ctrl=0.10, post_ctrl=0.12, pre_trt=0.11, post_trt=0.18)
    assert res["ok"] is True
    assert res["control_delta"] == pytest.approx(0.02)
    assert res["treatment_delta"] == pytest.approx(0.07)
    assert res["did_estimate"] == pytest.approx(0.05)
    assert "+0.0500" in res["summary"]
