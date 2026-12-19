"""Load the 9 raw Olist e-commerce CSV files into a local DuckDB database.

Idempotent: safe to re-run at any time (uses CREATE OR REPLACE TABLE).
Usage:
    python scripts/ingest_olist.py
"""

from __future__ import annotations

from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DB_PATH = PROJECT_ROOT / "data" / "marketplace.duckdb"

# Mapping: clean SQL table name -> raw Kaggle CSV filename
TABLE_FILES: dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}


def verify_raw_files() -> None:
    """Fail fast if any expected CSV is missing from data/raw/."""
    missing = [name for name in TABLE_FILES.values() if not (RAW_DIR / name).exists()]
    if missing:
        missing_str = "\n  - ".join(missing)
        raise FileNotFoundError(
            f"Missing raw CSV file(s) in {RAW_DIR}:\n  - {missing_str}"
        )


def ingest_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Load each CSV into a raw_* table using DuckDB's auto-typing."""
    con.execute("CREATE SCHEMA IF NOT EXISTS raw;")
    for table_name, filename in TABLE_FILES.items():
        csv_path = (RAW_DIR / filename).as_posix()
        # Note: read_csv_auto infers types cleanly; we store inside the `raw` schema
        # so clean analytical views (fct_*, dim_*) can live in `main` / `analytics`.
        con.execute(
            f"""
            CREATE OR REPLACE TABLE raw.{table_name} AS
            SELECT * FROM read_csv_auto('{csv_path}', header=true);
            """
        )


def print_summary(con: duckdb.DuckDBPyConnection) -> None:
    """Print row counts, column counts, orders date range, and notable NULL rates."""
    print(f"\nLoaded database: {DB_PATH}")
    print("-" * 68)
    print(f"{'Table':<24} {'Rows':>12} {'Cols':>6}  {'Top NULL Column (>1%)'}")
    print("-" * 68)

    for table_name in TABLE_FILES:
        row_count = con.execute(f"SELECT COUNT(*) FROM raw.{table_name}").fetchone()[0]
        cols_info = con.execute(f"PRAGMA table_info('raw.{table_name}')").fetchall()
        col_count = len(cols_info)

        # Find highest NULL% column (> 1%) to spot messy fields immediately.
        null_parts = [
            f"SUM(CASE WHEN \"{c[1]}\" IS NULL THEN 1 ELSE 0 END) AS \"{c[1]}\""
            for c in cols_info
        ]
        null_counts = con.execute(
            f"SELECT {', '.join(null_parts)} FROM raw.{table_name}"
        ).fetchone()

        worst_col = ""
        worst_pct = 0.0
        if row_count > 0:
            for c, n_null in zip(cols_info, null_counts, strict=True):
                pct = (n_null / row_count) * 100
                if pct > worst_pct:
                    worst_pct = pct
                    worst_col = c[1]

        null_note = f"{worst_col} ({worst_pct:.1f}%)" if worst_pct >= 1.0 else "none >1%"
        print(f"raw.{table_name:<20} {row_count:>12,} {col_count:>6}  {null_note}")

    print("-" * 68)
    min_dt, max_dt = con.execute(
        """
        SELECT MIN(order_purchase_timestamp), MAX(order_purchase_timestamp)
        FROM raw.orders
        """
    ).fetchone()
    print(f"raw.orders date range: {min_dt}  -->  {max_dt}\n")


def main() -> None:
    verify_raw_files()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH)) as con:
        ingest_tables(con)
        print_summary(con)


if __name__ == "__main__":
    main()
