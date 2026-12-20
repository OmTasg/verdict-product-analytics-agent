"""Automated tests verifying planted experiments and anomalies in DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from scipy import stats

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "marketplace.duckdb"


@pytest.fixture(scope="module")
def con() -> duckdb.DuckDBPyConnection:
    """Open a read-only DuckDB connection for the test module."""
    connection = duckdb.connect(str(DB_PATH), read_only=True)
    yield connection
    connection.close()


@pytest.mark.parametrize(
    "table_name",
    ["exp_assignments", "app_events", "support_tickets"],
)
def test_experiments_tables_exist_and_populated(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
) -> None:
    """All three seeded tables must exist and contain realistic row counts."""
    count = con.execute(f"SELECT COUNT(*) FROM experiments.{table_name}").fetchone()[0]
    assert 10_000 <= count <= 60_000


def test_exp_checkout_srm_detected(con: duckdb.DuckDBPyConnection) -> None:
    """exp_checkout_srm must exhibit a statistically significant SRM (p < 0.001)."""
    rows = con.execute(
        """
        SELECT variant, COUNT(*) AS n
        FROM experiments.exp_assignments
        WHERE experiment_id = 'exp_checkout_srm'
        GROUP BY variant
        ORDER BY variant
        """
    ).fetchall()
    counts = [r[1] for r in rows]
    assert len(counts) == 2
    _, p_value = stats.chisquare(counts)
    assert p_value < 0.001, f"Expected SRM p < 0.001, got {p_value}"


def test_exp_novelty_decay(con: duckdb.DuckDBPyConnection) -> None:
    """exp_novelty_decay should show positive lift on Days 1-3 and ~0pp by Days 10-14."""
    rows = con.execute(
        """
        SELECT
            CASE WHEN experiment_day <= 3 THEN 'early' ELSE 'late' END AS period,
            variant,
            AVG(CAST(converted AS DOUBLE)) AS cvr
        FROM experiments.exp_assignments
        WHERE experiment_id = 'exp_novelty_decay'
          AND (experiment_day <= 3 OR experiment_day >= 10)
        GROUP BY period, variant
        """
    ).fetchall()
    lookup = {(p, v): c for p, v, c in rows}
    early_lift = lookup[("early", "treatment")] - lookup[("early", "control")]
    late_lift = lookup[("late", "treatment")] - lookup[("late", "control")]
    assert early_lift > 0.035, f"Expected strong early lift, got {early_lift:.4f}"
    assert abs(late_lift) < 0.02, f"Expected decayed late lift near 0, got {late_lift:.4f}"


def test_exp_simpsons_paradox_flips_direction(con: duckdb.DuckDBPyConnection) -> None:
    """Treatment must win overall while losing inside BOTH mobile and desktop."""
    overall = dict(
        con.execute(
            """
            SELECT variant, AVG(CAST(converted AS DOUBLE))
            FROM experiments.exp_assignments
            WHERE experiment_id = 'exp_simpsons_paradox'
            GROUP BY variant
            """
        ).fetchall()
    )
    assert overall["treatment"] > overall["control"]

    by_device = con.execute(
        """
        SELECT device_type, variant, AVG(CAST(converted AS DOUBLE))
        FROM experiments.exp_assignments
        WHERE experiment_id = 'exp_simpsons_paradox'
        GROUP BY device_type, variant
        """
    ).fetchall()
    lookup = {(d, v): c for d, v, c in by_device}
    for device in ("mobile", "desktop"):
        assert lookup[(device, "treatment")] < lookup[(device, "control")], (
            f"Expected treatment < control inside {device}"
        )


def test_exp_guardrail_regression(con: duckdb.DuckDBPyConnection) -> None:
    """Treatment lifts conversion but worsens refund_rate and review_score."""
    rows = con.execute(
        """
        SELECT
            variant,
            AVG(CAST(converted AS DOUBLE)) AS cvr,
            AVG(CAST(refunded AS DOUBLE)) FILTER (WHERE converted) AS refund_rate,
            AVG(CAST(review_score AS DOUBLE)) FILTER (WHERE converted) AS avg_review
        FROM experiments.exp_assignments
        WHERE experiment_id = 'exp_guardrail_regression'
        GROUP BY variant
        """
    ).fetchall()
    stats_by_var = {v: (cvr, ref, rev) for v, cvr, ref, rev in rows}
    ctrl_cvr, ctrl_ref, ctrl_rev = stats_by_var["control"]
    trt_cvr, trt_ref, trt_rev = stats_by_var["treatment"]
    assert trt_cvr > ctrl_cvr + 0.015
    assert trt_ref > ctrl_ref + 0.05
    assert trt_rev < ctrl_rev - 0.5


def test_exp_null_result_not_significant(con: duckdb.DuckDBPyConnection) -> None:
    """exp_null_result must be clean 50/50 with conversion p-value > 0.2."""
    rows = con.execute(
        """
        SELECT
            variant,
            SUM(CAST(converted AS INT)) AS conv,
            COUNT(*) - SUM(CAST(converted AS INT)) AS non_conv
        FROM experiments.exp_assignments
        WHERE experiment_id = 'exp_null_result'
        GROUP BY variant
        ORDER BY variant
        """
    ).fetchall()
    table = [[r[1], r[2]] for r in rows]
    _, p_value, _, _ = stats.chi2_contingency(table)
    assert p_value > 0.2, f"Expected null result p > 0.2, got {p_value}"


def test_ios_checkout_bug_signal(con: duckdb.DuckDBPyConnection) -> None:
    """ios 4.2.0 checkout completion drops sharply starting 2018-07-12."""
    rows = con.execute(
        """
        SELECT
            CASE WHEN event_date < DATE '2018-07-12' THEN 'pre' ELSE 'post' END AS period,
            AVG(CAST(checkout_completed AS DOUBLE)) FILTER (WHERE checkout_started) AS comp_rate
        FROM experiments.app_events
        WHERE platform = 'ios'
          AND app_version = '4.2.0'
          AND event_date <= DATE '2018-07-31'
        GROUP BY period
        """
    ).fetchall()
    rates = dict(rows)
    assert rates["pre"] - rates["post"] > 0.30


def test_bot_outlier_spike_signal(con: duckdb.DuckDBPyConnection) -> None:
    """web_other promo_scraper spike adds thousands of sessions with near-zero conversion."""
    sessions, cvr = con.execute(
        """
        SELECT
            COUNT(*),
            AVG(CAST(checkout_completed AS DOUBLE))
        FROM experiments.app_events
        WHERE device_type = 'web_other'
          AND traffic_source = 'promo_scraper'
          AND event_date BETWEEN DATE '2018-06-18' AND DATE '2018-06-20'
        """
    ).fetchone()
    assert sessions == 6_000
    assert cvr < 0.005


def test_carrier_sla_collapse_signal(con: duckdb.DuckDBPyConnection) -> None:
    """RJ shipping_delay tickets spike dramatically in May 2018."""
    may_rj, other_months_rj_avg = con.execute(
        """
        WITH monthly AS (
            SELECT DATE_TRUNC('month', created_date) AS m, COUNT(*) AS n
            FROM experiments.support_tickets
            WHERE customer_state = 'RJ'
              AND category = 'shipping_delay'
            GROUP BY m
        )
        SELECT
            MAX(n) FILTER (WHERE m = DATE '2018-05-01'),
            AVG(n) FILTER (WHERE m <> DATE '2018-05-01')
        FROM monthly
        """
    ).fetchone()
    assert may_rj > other_months_rj_avg * 5
