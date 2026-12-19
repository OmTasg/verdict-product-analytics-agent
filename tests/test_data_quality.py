"""Automated data quality tests for the `analytics` star schema."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "marketplace.duckdb"
EXPECTED_ORDERS_COUNT = 99_441

VIEW_PRIMARY_KEYS: list[tuple[str, tuple[str, ...]]] = [
    ("dim_customers", ("customer_id",)),
    ("dim_sellers", ("seller_id",)),
    ("dim_products", ("product_id",)),
    ("dim_geolocation", ("geolocation_zip_code_prefix",)),
    ("fct_orders", ("order_id",)),
    ("fct_order_items", ("order_id", "order_item_id")),
]


@pytest.fixture(scope="module")
def con() -> duckdb.DuckDBPyConnection:
    """Open a read-only DuckDB connection for the test module."""
    connection = duckdb.connect(str(DB_PATH), read_only=True)
    yield connection
    connection.close()


def test_fct_orders_matches_raw_orders_count(con: duckdb.DuckDBPyConnection) -> None:
    """Zero fan-out: fct_orders must have the exact same row count as raw.orders."""
    raw_count = con.execute("SELECT COUNT(*) FROM raw.orders").fetchone()[0]
    fct_count = con.execute("SELECT COUNT(*) FROM analytics.fct_orders").fetchone()[0]

    assert raw_count == EXPECTED_ORDERS_COUNT
    assert fct_count == raw_count


@pytest.mark.parametrize(("view_name", "pk_cols"), VIEW_PRIMARY_KEYS)
def test_primary_key_uniqueness(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    pk_cols: tuple[str, ...],
) -> None:
    """Every analytics view must be unique on its declared primary key."""
    total_rows = con.execute(f"SELECT COUNT(*) FROM analytics.{view_name}").fetchone()[0]
    if len(pk_cols) == 1:
        distinct_pks = con.execute(
            f"SELECT COUNT(DISTINCT {pk_cols[0]}) FROM analytics.{view_name}"
        ).fetchone()[0]
    else:
        cols_csv = ", ".join(pk_cols)
        distinct_pks = con.execute(
            f"SELECT COUNT(*) FROM (SELECT DISTINCT {cols_csv} FROM analytics.{view_name})"
        ).fetchone()[0]

    assert total_rows > 0
    assert distinct_pks == total_rows, (
        f"analytics.{view_name} has {total_rows - distinct_pks} duplicate key(s) on {pk_cols}"
    )
