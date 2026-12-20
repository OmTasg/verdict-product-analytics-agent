"""Unit tests for the read-only DuckDB SQL tool and semantic layer helpers."""

from __future__ import annotations

import pytest

from analytics_agent.tools import get_metric_def, get_schema, run_sql


def test_valid_select_query_succeeds() -> None:
    res = run_sql("SELECT COUNT(*) AS n FROM analytics.fct_orders")
    assert res["ok"] is True
    assert res["error"] is None
    assert res["columns"] == ["n"]
    assert res["rows"] == [[99441]]
    assert res["row_count_returned"] == 1
    assert res["truncated"] is False


def test_valid_with_cte_query_succeeds() -> None:
    res = run_sql(
        """
        -- leading comment should be stripped cleanly
        WITH delivered AS (
            SELECT order_id
            FROM analytics.fct_orders
            WHERE is_delivered
        )
        SELECT COUNT(*) AS delivered_cnt FROM delivered;
        """
    )
    assert res["ok"] is True
    assert res["columns"] == ["delivered_cnt"]
    assert res["row_count_returned"] == 1
    assert res["rows"][0][0] > 90_000


def test_column_names_with_blocked_substrings_are_allowed() -> None:
    res_created = run_sql(
        "SELECT created_date FROM experiments.support_tickets LIMIT 3"
    )
    assert res_created["ok"] is True
    assert res_created["row_count_returned"] == 3

    res_updated = run_sql(
        "SELECT order_id AS updated_at FROM analytics.fct_orders LIMIT 2"
    )
    assert res_updated["ok"] is True
    assert res_updated["columns"] == ["updated_at"]
    assert res_updated["row_count_returned"] == 2


@pytest.mark.parametrize(
    "bad_query",
    [
        "DROP TABLE analytics.fct_orders",
        "DELETE FROM experiments.app_events WHERE 1=1",
        "INSERT INTO experiments.app_events VALUES (1)",
        "CREATE TABLE evil (id INT)",
        "SELECT 1; DROP TABLE analytics.fct_orders",
        "COPY analytics.fct_orders TO '/tmp/out.csv'",
        "UPDATE experiments.app_events SET platform = 'x'",
        "PRAGMA table_info('raw.orders')",
    ],
)
def test_unsafe_queries_are_rejected(bad_query: str) -> None:
    res = run_sql(bad_query)
    assert res["ok"] is False
    assert res["error"]
    assert res["rows"] == []
    assert res["row_count_returned"] == 0


def test_row_cap_truncation() -> None:
    res = run_sql("SELECT order_id FROM analytics.fct_orders", max_rows=5)
    assert res["ok"] is True
    assert res["row_count_returned"] == 5
    assert len(res["rows"]) == 5
    assert res["truncated"] is True


def test_sql_syntax_error_returns_structured_error() -> None:
    res = run_sql("SELECT FROMM analytics.fct_orders")
    assert res["ok"] is False
    assert res["error"]
    assert res["rows"] == []


def test_get_schema_contains_analytics_and_experiments_only() -> None:
    schema_text = get_schema()
    assert "analytics.fct_orders" in schema_text
    assert "experiments.exp_assignments" in schema_text
    assert "raw.orders" not in schema_text


def test_get_metric_def_valid_and_unknown() -> None:
    found = get_metric_def("on_time_delivery_rate")
    assert found["ok"] is True
    assert found["metric"] == "on_time_delivery_rate"
    assert "formula_sql" in found["definition"]
    assert "caveats" in found["definition"]

    missing = get_metric_def("nonexistent_metric")
    assert missing["ok"] is False
    assert "nonexistent_metric" in missing["error"]
    assert "on_time_delivery_rate" in missing["available_metrics"]
    assert len(missing["available_metrics"]) == 8
