"""Run automated data quality checks against `analytics.*` views.

Writes a concise Markdown audit report to docs/DATA_QUALITY.md.

Usage:
    python scripts/dq_audit.py
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "marketplace.duckdb"
REPORT_PATH = PROJECT_ROOT / "docs" / "DATA_QUALITY.md"

PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "dim_customers": ("customer_id",),
    "dim_sellers": ("seller_id",),
    "dim_products": ("product_id",),
    "dim_geolocation": ("geolocation_zip_code_prefix",),
    "fct_orders": ("order_id",),
    "fct_order_items": ("order_id", "order_item_id"),
}

FOREIGN_KEYS: list[tuple[str, str, str, str]] = [
    ("fct_orders", "customer_id", "dim_customers", "customer_id"),
    ("fct_order_items", "order_id", "fct_orders", "order_id"),
    ("fct_order_items", "product_id", "dim_products", "product_id"),
    ("fct_order_items", "seller_id", "dim_sellers", "seller_id"),
]

KEY_NULL_CHECKS: list[tuple[str, str]] = [
    ("fct_orders", "order_id"),
    ("fct_orders", "customer_id"),
    ("fct_orders", "order_status"),
    ("fct_orders", "order_purchase_timestamp"),
    ("fct_orders", "order_delivered_customer_date"),
    ("fct_orders", "order_estimated_delivery_date"),
    ("fct_orders", "delivery_days"),
    ("fct_orders", "is_late"),
    ("fct_orders", "review_score"),
    ("fct_order_items", "product_id"),
    ("fct_order_items", "seller_id"),
    ("fct_order_items", "price"),
    ("fct_order_items", "freight_value"),
    ("dim_products", "product_category_name_english"),
    ("dim_geolocation", "geolocation_lat"),
    ("dim_geolocation", "geolocation_lng"),
]


@dataclass(frozen=True)
class PkCheckResult:
    view: str
    pk_cols: tuple[str, ...]
    row_count: int
    distinct_pk_count: int

    @property
    def duplicates(self) -> int:
        return self.row_count - self.distinct_pk_count

    @property
    def passed(self) -> bool:
        return self.duplicates == 0


@dataclass(frozen=True)
class FkCheckResult:
    child_view: str
    child_col: str
    parent_view: str
    parent_col: str
    orphan_count: int

    @property
    def passed(self) -> bool:
        return self.orphan_count == 0


@dataclass(frozen=True)
class NullCheckResult:
    view: str
    column: str
    null_count: int
    total_rows: int

    @property
    def null_pct(self) -> float:
        return (self.null_count / self.total_rows * 100.0) if self.total_rows else 0.0


@dataclass(frozen=True)
class OutlierResult:
    label: str
    count: int
    detail: str


def run_audit(
    db_path: Path = DB_PATH,
) -> tuple[
    int,
    int,
    list[PkCheckResult],
    list[FkCheckResult],
    list[NullCheckResult],
    list[OutlierResult],
]:
    """Execute all DQ checks against the DuckDB analytics schema."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        raw_orders_count: int = con.execute("SELECT COUNT(*) FROM raw.orders").fetchone()[0]
        fct_orders_count: int = con.execute(
            "SELECT COUNT(*) FROM analytics.fct_orders"
        ).fetchone()[0]

        pk_results: list[PkCheckResult] = []
        for view, pk_cols in PRIMARY_KEYS.items():
            row_count = con.execute(f"SELECT COUNT(*) FROM analytics.{view}").fetchone()[0]
            if len(pk_cols) == 1:
                distinct_sql = f"SELECT COUNT(DISTINCT {pk_cols[0]}) FROM analytics.{view}"
            else:
                cols_csv = ", ".join(pk_cols)
                distinct_sql = (
                    f"SELECT COUNT(*) FROM (SELECT DISTINCT {cols_csv} FROM analytics.{view})"
                )
            distinct_count = con.execute(distinct_sql).fetchone()[0]
            pk_results.append(PkCheckResult(view, pk_cols, row_count, distinct_count))

        fk_results: list[FkCheckResult] = []
        for child_view, child_col, parent_view, parent_col in FOREIGN_KEYS:
            orphan_count = con.execute(
                f"""
                SELECT COUNT(*)
                FROM analytics.{child_view} AS c
                LEFT JOIN analytics.{parent_view} AS p
                    ON c.{child_col} = p.{parent_col}
                WHERE c.{child_col} IS NOT NULL
                    AND p.{parent_col} IS NULL
                """
            ).fetchone()[0]
            fk_results.append(
                FkCheckResult(child_view, child_col, parent_view, parent_col, orphan_count)
            )

        null_results: list[NullCheckResult] = []
        for view, col in KEY_NULL_CHECKS:
            null_count, total_rows = con.execute(
                f"""
                SELECT
                    SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END),
                    COUNT(*)
                FROM analytics.{view}
                """
            ).fetchone()
            null_results.append(NullCheckResult(view, col, null_count, total_rows))

        neg_delivery = con.execute(
            "SELECT COUNT(*) FROM analytics.fct_orders WHERE delivery_days < 0"
        ).fetchone()[0]
        extreme_delivery = con.execute(
            "SELECT COUNT(*) FROM analytics.fct_orders WHERE delivery_days > 90"
        ).fetchone()[0]
        max_delivery = con.execute(
            "SELECT MAX(delivery_days) FROM analytics.fct_orders"
        ).fetchone()[0]
        zero_orders = con.execute(
            "SELECT COUNT(*) FROM analytics.fct_orders WHERE order_total <= 0"
        ).fetchone()[0]
        zero_payments = con.execute(
            "SELECT COUNT(*) FROM analytics.fct_orders WHERE payment_total <= 0"
        ).fetchone()[0]
        no_item_orders = con.execute(
            "SELECT COUNT(*) FROM analytics.fct_orders WHERE item_count = 0"
        ).fetchone()[0]
        neg_price = con.execute(
            "SELECT COUNT(*) FROM analytics.fct_order_items WHERE price < 0 OR freight_value < 0"
        ).fetchone()[0]
        delivered_missing_date = con.execute(
            """
            SELECT COUNT(*)
            FROM analytics.fct_orders
            WHERE is_delivered AND order_delivered_customer_date IS NULL
            """
        ).fetchone()[0]
        non_delivered_with_date = con.execute(
            """
            SELECT COUNT(*)
            FROM analytics.fct_orders
            WHERE NOT is_delivered AND order_delivered_customer_date IS NOT NULL
            """
        ).fetchone()[0]
        unknown_cat_products = con.execute(
            """
            SELECT COUNT(*)
            FROM analytics.dim_products
            WHERE product_category_name_english = 'unknown'
            """
        ).fetchone()[0]
        raw_geo_rows = con.execute("SELECT COUNT(*) FROM raw.geolocation").fetchone()[0]
        dim_geo_rows = con.execute("SELECT COUNT(*) FROM analytics.dim_geolocation").fetchone()[0]
        raw_review_dups = con.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM raw.order_reviews"
        ).fetchone()[0]

        outliers = [
            OutlierResult(
                "Negative `delivery_days` (< 0)",
                neg_delivery,
                "Delivered timestamp precedes purchase timestamp",
            ),
            OutlierResult(
                "Extreme `delivery_days` (> 90)",
                extreme_delivery,
                (
                    f"Max observed `delivery_days` = {max_delivery:.2f}"
                    if max_delivery is not None
                    else "N/A"
                ),
            ),
            OutlierResult(
                "Orders with `order_total <= 0`",
                zero_orders,
                (
                    f"Includes {no_item_orders:,} orders with `item_count = 0` "
                    "(mostly canceled/unavailable)"
                ),
            ),
            OutlierResult(
                "Orders with `payment_total <= 0`",
                zero_payments,
                "Orders with no payment record or zero total payment",
            ),
            OutlierResult(
                "Items with negative `price` or `freight_value`",
                neg_price,
                "Checked on `analytics.fct_order_items`",
            ),
            OutlierResult(
                "Delivered orders missing `order_delivered_customer_date`",
                delivered_missing_date,
                "`order_status = 'delivered'` but delivery timestamp is NULL",
            ),
            OutlierResult(
                "Non-delivered orders with `order_delivered_customer_date`",
                non_delivered_with_date,
                "Typically canceled after delivery timestamp was recorded",
            ),
            OutlierResult(
                "Products coalesced to `'unknown'` category",
                unknown_cat_products,
                "Missing in `raw.products` (coalesced cleanly in `dim_products`)",
            ),
            OutlierResult(
                "Geolocation deduplication reduction",
                raw_geo_rows - dim_geo_rows,
                f"Collapsed {raw_geo_rows:,} raw rows to {dim_geo_rows:,} unique zip prefixes",
            ),
            OutlierResult(
                "Duplicate `order_id` reviews removed",
                raw_review_dups,
                "Deduplicated to latest `review_creation_date` in `fct_orders`",
            ),
        ]

    return raw_orders_count, fct_orders_count, pk_results, fk_results, null_results, outliers


def render_report(
    raw_orders_count: int,
    fct_orders_count: int,
    pk_results: list[PkCheckResult],
    fk_results: list[FkCheckResult],
    null_results: list[NullCheckResult],
    outliers: list[OutlierResult],
) -> str:
    """Format audit findings as a concise Markdown document."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    fanout_pass = raw_orders_count == fct_orders_count
    fanout_status = "PASS" if fanout_pass else "FAIL"
    all_pk_pass = all(r.passed for r in pk_results)
    all_fk_pass = all(r.passed for r in fk_results)

    lines = [
        "# Data Quality Audit (`analytics` Star Schema)",
        "",
        f"Generated: `{timestamp}` from `data/marketplace.duckdb`",
        "",
        "## Summary",
        "",
        f"- **Zero fan-out check (`fct_orders` vs `raw.orders`)**: **{fanout_status}** "
        f"(`{fct_orders_count:,}` vs `{raw_orders_count:,}` rows)",
        f"- **Primary key uniqueness**: **{'PASS' if all_pk_pass else 'FAIL'}** "
        f"({sum(r.passed for r in pk_results)}/{len(pk_results)} views unique)",
        f"- **Referential integrity (no orphan FKs)**: **{'PASS' if all_fk_pass else 'FAIL'}** "
        f"({sum(r.passed for r in fk_results)}/{len(fk_results)} checks clean)",
        "",
        "## 1. Primary Key Uniqueness",
        "",
        "| View | Primary Key | Rows | Distinct PKs | Duplicates | Status |",
        "| --- | --- | ---: | ---: | ---: | :---: |",
    ]
    for r in pk_results:
        pk_label = ", ".join(f"`{c}`" for c in r.pk_cols)
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `analytics.{r.view}` | {pk_label} | {r.row_count:,} | "
            f"{r.distinct_pk_count:,} | {r.duplicates:,} | {status} |"
        )

    lines.extend(
        [
            "",
            "## 2. Orphan Foreign Key Checks",
            "",
            "| Child View.Column | Parent View.Column | Orphan Rows | Status |",
            "| --- | --- | ---: | :---: |",
        ]
    )
    for fk in fk_results:
        status = "PASS" if fk.passed else "FAIL"
        lines.append(
            f"| `analytics.{fk.child_view}.{fk.child_col}` | "
            f"`analytics.{fk.parent_view}.{fk.parent_col}` | {fk.orphan_count:,} | {status} |"
        )

    lines.extend(
        [
            "",
            "## 3. NULL Rates on Key Columns",
            "",
            "| View | Column | NULL Count | NULL Rate |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for nr in null_results:
        lines.append(
            f"| `analytics.{nr.view}` | `{nr.column}` | {nr.null_count:,} | {nr.null_pct:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Outliers & Known Olist Caveats",
            "",
            "| Check | Count | Notes |",
            "| --- | ---: | --- |",
        ]
    )
    for out in outliers:
        lines.append(f"| {out.label} | {out.count:,} | {out.detail} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    results = run_audit()
    report = render_report(*results)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote data quality audit report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
