# Data Quality Audit (`analytics` Star Schema)

Generated: `2026-12-19 20:08 UTC` from `data/marketplace.duckdb`

## Summary

- **Zero fan-out check (`fct_orders` vs `raw.orders`)**: **PASS** (`99,441` vs `99,441` rows)
- **Primary key uniqueness**: **PASS** (6/6 views unique)
- **Referential integrity (no orphan FKs)**: **PASS** (4/4 checks clean)

## 1. Primary Key Uniqueness

| View | Primary Key | Rows | Distinct PKs | Duplicates | Status |
| --- | --- | ---: | ---: | ---: | :---: |
| `analytics.dim_customers` | `customer_id` | 99,441 | 99,441 | 0 | PASS |
| `analytics.dim_sellers` | `seller_id` | 3,095 | 3,095 | 0 | PASS |
| `analytics.dim_products` | `product_id` | 32,951 | 32,951 | 0 | PASS |
| `analytics.dim_geolocation` | `geolocation_zip_code_prefix` | 19,015 | 19,015 | 0 | PASS |
| `analytics.fct_orders` | `order_id` | 99,441 | 99,441 | 0 | PASS |
| `analytics.fct_order_items` | `order_id`, `order_item_id` | 112,650 | 112,650 | 0 | PASS |

## 2. Orphan Foreign Key Checks

| Child View.Column | Parent View.Column | Orphan Rows | Status |
| --- | --- | ---: | :---: |
| `analytics.fct_orders.customer_id` | `analytics.dim_customers.customer_id` | 0 | PASS |
| `analytics.fct_order_items.order_id` | `analytics.fct_orders.order_id` | 0 | PASS |
| `analytics.fct_order_items.product_id` | `analytics.dim_products.product_id` | 0 | PASS |
| `analytics.fct_order_items.seller_id` | `analytics.dim_sellers.seller_id` | 0 | PASS |

## 3. NULL Rates on Key Columns

| View | Column | NULL Count | NULL Rate |
| --- | --- | ---: | ---: |
| `analytics.fct_orders` | `order_id` | 0 | 0.00% |
| `analytics.fct_orders` | `customer_id` | 0 | 0.00% |
| `analytics.fct_orders` | `order_status` | 0 | 0.00% |
| `analytics.fct_orders` | `order_purchase_timestamp` | 0 | 0.00% |
| `analytics.fct_orders` | `order_delivered_customer_date` | 2,965 | 2.98% |
| `analytics.fct_orders` | `order_estimated_delivery_date` | 0 | 0.00% |
| `analytics.fct_orders` | `delivery_days` | 2,965 | 2.98% |
| `analytics.fct_orders` | `is_late` | 2,965 | 2.98% |
| `analytics.fct_orders` | `review_score` | 768 | 0.77% |
| `analytics.fct_order_items` | `product_id` | 0 | 0.00% |
| `analytics.fct_order_items` | `seller_id` | 0 | 0.00% |
| `analytics.fct_order_items` | `price` | 0 | 0.00% |
| `analytics.fct_order_items` | `freight_value` | 0 | 0.00% |
| `analytics.dim_products` | `product_category_name_english` | 0 | 0.00% |
| `analytics.dim_geolocation` | `geolocation_lat` | 0 | 0.00% |
| `analytics.dim_geolocation` | `geolocation_lng` | 0 | 0.00% |

## 4. Outliers & Known Olist Caveats

| Check | Count | Notes |
| --- | ---: | --- |
| Negative `delivery_days` (< 0) | 0 | Delivered timestamp precedes purchase timestamp |
| Extreme `delivery_days` (> 90) | 77 | Max observed `delivery_days` = 209.63 |
| Orders with `order_total <= 0` | 775 | Includes 775 orders with `item_count = 0` (mostly canceled/unavailable) |
| Orders with `payment_total <= 0` | 4 | Orders with no payment record or zero total payment |
| Items with negative `price` or `freight_value` | 0 | Checked on `analytics.fct_order_items` |
| Delivered orders missing `order_delivered_customer_date` | 8 | `order_status = 'delivered'` but delivery timestamp is NULL |
| Non-delivered orders with `order_delivered_customer_date` | 6 | Typically canceled after delivery timestamp was recorded |
| Products coalesced to `'unknown'` category | 610 | Missing in `raw.products` (coalesced cleanly in `dim_products`) |
| Geolocation deduplication reduction | 981,148 | Collapsed 1,000,163 raw rows to 19,015 unique zip prefixes |
| Duplicate `order_id` reviews removed | 551 | Deduplicated to latest `review_creation_date` in `fct_orders` |
