"""Build the `analytics` star-schema views in data/marketplace.duckdb.

Idempotent: safe to re-run at any time (uses CREATE OR REPLACE VIEW).
Does not modify any tables in the `raw` schema.

Usage:
    python scripts/build_star_schema.py
"""

from __future__ import annotations

from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "marketplace.duckdb"

VIEW_DEFINITIONS: dict[str, str] = {
    "dim_customers": """
        SELECT
            customer_id,
            customer_unique_id,
            customer_zip_code_prefix,
            customer_city,
            customer_state
        FROM raw.customers
    """,
    "dim_sellers": """
        SELECT
            seller_id,
            seller_zip_code_prefix,
            seller_city,
            seller_state
        FROM raw.sellers
    """,
    "dim_products": """
        SELECT
            p.product_id,
            COALESCE(
                t.product_category_name_english,
                p.product_category_name,
                'unknown'
            ) AS product_category_name_english,
            COALESCE(p.product_category_name, 'unknown') AS product_category_name,
            p.product_name_lenght AS product_name_length,
            p.product_description_lenght AS product_description_length,
            p.product_photos_qty,
            p.product_weight_g,
            p.product_length_cm,
            p.product_height_cm,
            p.product_width_cm
        FROM raw.products AS p
        LEFT JOIN raw.category_translation AS t
            ON p.product_category_name = t.product_category_name
    """,
    "dim_geolocation": """
        SELECT
            geolocation_zip_code_prefix,
            AVG(geolocation_lat) AS geolocation_lat,
            AVG(geolocation_lng) AS geolocation_lng,
            MODE(geolocation_city) AS geolocation_city,
            MODE(geolocation_state) AS geolocation_state,
            COUNT(*) AS source_row_count
        FROM raw.geolocation
        GROUP BY geolocation_zip_code_prefix
    """,
    "fct_orders": """
        WITH order_items_agg AS (
            SELECT
                order_id,
                COUNT(*) AS item_count,
                ROUND(SUM(price), 2) AS item_total,
                ROUND(SUM(freight_value), 2) AS freight_total
            FROM raw.order_items
            GROUP BY order_id
        ),
        order_payments_agg AS (
            SELECT
                order_id,
                COUNT(*) AS payment_count,
                ROUND(SUM(payment_value), 2) AS payment_total
            FROM raw.order_payments
            GROUP BY order_id
        ),
        latest_reviews AS (
            SELECT
                order_id,
                review_id,
                review_score,
                review_creation_date,
                review_answer_timestamp
            FROM raw.order_reviews
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY order_id
                ORDER BY
                    review_creation_date DESC NULLS LAST,
                    review_answer_timestamp DESC NULLS LAST,
                    review_id DESC
            ) = 1
        )
        SELECT
            o.order_id,
            o.customer_id,
            o.order_status,
            o.order_purchase_timestamp,
            o.order_approved_at,
            o.order_delivered_carrier_date,
            o.order_delivered_customer_date,
            o.order_estimated_delivery_date,
            COALESCE(i.item_count, 0) AS item_count,
            COALESCE(i.item_total, 0.0) AS item_total,
            COALESCE(i.freight_total, 0.0) AS freight_total,
            ROUND(COALESCE(i.item_total, 0.0) + COALESCE(i.freight_total, 0.0), 2) AS order_total,
            COALESCE(p.payment_count, 0) AS payment_count,
            COALESCE(p.payment_total, 0.0) AS payment_total,
            r.review_id,
            r.review_score,
            r.review_creation_date,
            (o.order_status = 'delivered') AS is_delivered,
            CASE
                WHEN o.order_delivered_customer_date IS NOT NULL
                    THEN ROUND(
                        DATEDIFF(
                            'second',
                            o.order_purchase_timestamp,
                            o.order_delivered_customer_date
                        ) / 86400.0,
                        2
                    )
                ELSE NULL
            END AS delivery_days,
            CASE
                WHEN o.order_delivered_customer_date IS NOT NULL
                    AND o.order_estimated_delivery_date IS NOT NULL
                    THEN (o.order_delivered_customer_date > o.order_estimated_delivery_date)
                ELSE NULL
            END AS is_late
        FROM raw.orders AS o
        LEFT JOIN order_items_agg AS i
            ON o.order_id = i.order_id
        LEFT JOIN order_payments_agg AS p
            ON o.order_id = p.order_id
        LEFT JOIN latest_reviews AS r
            ON o.order_id = r.order_id
    """,
    "fct_order_items": """
        SELECT
            i.order_id,
            i.order_item_id,
            i.product_id,
            i.seller_id,
            i.shipping_limit_date,
            i.price,
            i.freight_value,
            ROUND(i.price + i.freight_value, 2) AS line_total,
            p.product_category_name_english,
            p.product_category_name,
            p.product_weight_g,
            s.seller_zip_code_prefix,
            s.seller_city,
            s.seller_state
        FROM raw.order_items AS i
        LEFT JOIN analytics.dim_products AS p
            ON i.product_id = p.product_id
        LEFT JOIN analytics.dim_sellers AS s
            ON i.seller_id = s.seller_id
    """,
}


def build_star_schema(db_path: Path = DB_PATH) -> dict[str, int]:
    """Create or replace all analytics star-schema views and return row counts."""
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB database not found at {db_path}")

    row_counts: dict[str, int] = {}
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS analytics;")
        for view_name, query in VIEW_DEFINITIONS.items():
            con.execute(f"CREATE OR REPLACE VIEW analytics.{view_name} AS {query};")
        for view_name in VIEW_DEFINITIONS:
            count = con.execute(f"SELECT COUNT(*) FROM analytics.{view_name}").fetchone()[0]
            row_counts[view_name] = count
    return row_counts


def main() -> None:
    row_counts = build_star_schema()
    print(f"\nBuilt analytics star schema in: {DB_PATH}")
    print("-" * 44)
    print(f"{'View':<28} {'Rows':>12}")
    print("-" * 44)
    for view_name, count in row_counts.items():
        print(f"analytics.{view_name:<18} {count:>12,}")
    print("-" * 44 + "\n")


if __name__ == "__main__":
    main()
