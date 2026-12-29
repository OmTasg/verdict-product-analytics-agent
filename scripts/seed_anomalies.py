"""Seed deterministic planted anomalies and A/B experiments into DuckDB.

Creates the `experiments` schema in data/marketplace.duckdb with three tables:
  - experiments.exp_assignments (~35,000 rows across 5 A/B tests)
  - experiments.app_events      (~27,420 rows with iOS bug + bot traffic spike)
  - experiments.support_tickets (~15,970 rows with iOS bug + RJ carrier outage)

Idempotent & deterministic (random.seed(42) and np.random.default_rng(42)).
Does not modify any existing `raw.*` or `analytics.*` objects.

Usage:
    python scripts/seed_anomalies.py
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "marketplace.duckdb"
SEED = 42

STATES: tuple[str, ...] = ("SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF")
STATE_PROBS: np.ndarray = np.array([0.42, 0.14, 0.12, 0.08, 0.08, 0.06, 0.06, 0.04])


def _load_customer_pool(con: duckdb.DuckDBPyConnection, limit: int = 20_000) -> list[str]:
    """Fetch real Olist customer_unique_id values, or synthetic IDs if analytics.* is absent."""
    exists = con.execute(
        """
        SELECT COUNT(*) FROM information_schema.tables
        WHERE table_schema = 'analytics' AND table_name = 'dim_customers'
        """
    ).fetchone()[0]
    if not exists:
        return [f"cust_{i:06d}" for i in range(limit)]
    rows = con.execute(
        f"""
        SELECT DISTINCT customer_unique_id
        FROM analytics.dim_customers
        ORDER BY customer_unique_id
        LIMIT {limit}
        """
    ).fetchall()
    return [r[0] for r in rows]


def _build_exp_assignments(
    rng: np.random.Generator,
    user_pool: list[str],
) -> pd.DataFrame:
    """Generate 35,000 assignment rows across 5 planted A/B experiments."""
    records: list[pd.DataFrame] = []
    idx_counter = 0

    def next_ids(n: int, prefix: str) -> list[str]:
        nonlocal idx_counter
        ids = [f"{prefix}_{idx_counter + i:06d}" for i in range(n)]
        idx_counter += n
        return ids

    def sample_users(n: int) -> np.ndarray:
        return np.array(user_pool)[rng.integers(0, len(user_pool), size=n)]

    def make_timestamps(start: date, days: np.ndarray, n: int) -> list[datetime]:
        seconds = rng.integers(0, 86_400, size=n)
        return [
            datetime.combine(start + timedelta(days=int(d) - 1), datetime.min.time())
            + timedelta(seconds=int(s))
            for d, s in zip(days, seconds, strict=True)
        ]

    # 1. exp_checkout_srm (2018-05-01 .. 2018-05-14, N=6,000)
    # Clear SRM (~53.5% treatment / 46.5% control on a 50/50 design).
    n = 6_000
    variants = rng.choice(["control", "treatment"], size=n, p=[0.465, 0.535])
    days = rng.integers(1, 15, size=n)
    devices = rng.choice(["mobile", "desktop"], size=n, p=[0.62, 0.38])
    conv_prob = np.where(variants == "treatment", 0.132, 0.108)
    converted = rng.random(n) < conv_prob
    order_val = np.where(converted, np.round(rng.lognormal(4.8, 0.55, size=n), 2), 0.0)
    refunded = converted & (rng.random(n) < 0.035)
    review = np.where(
        converted,
        rng.choice([1, 2, 3, 4, 5], size=n, p=[0.07, 0.04, 0.09, 0.22, 0.58]),
        np.nan,
    )
    records.append(
        pd.DataFrame(
            {
                "assignment_id": next_ids(n, "asg"),
                "experiment_id": "exp_checkout_srm",
                "user_id": sample_users(n),
                "variant": variants,
                "assigned_at": make_timestamps(date(2018, 5, 1), days, n),
                "experiment_day": days,
                "device_type": devices,
                "customer_state": rng.choice(STATES, size=n, p=STATE_PROBS),
                "converted": converted,
                "order_value": order_val,
                "refunded": refunded,
                "review_score": review,
            }
        )
    )

    # 2. exp_novelty_decay (2018-06-01 .. 2018-06-14, N=7,000)
    # Strong +6pp lift on Days 1-3 that decays to ~0pp by Days 10-14.
    n = 7_000
    variants = np.array(["control"] * (n // 2) + ["treatment"] * (n // 2))
    rng.shuffle(variants)
    days = rng.integers(1, 15, size=n)
    devices = rng.choice(["mobile", "desktop"], size=n, p=[0.60, 0.40])
    lift = np.select(
        [days <= 3, days <= 6, days <= 9],
        [0.06, 0.03, 0.01],
        default=0.0,
    )
    conv_prob = np.where(variants == "treatment", 0.12 + lift, 0.12)
    converted = rng.random(n) < conv_prob
    order_val = np.where(converted, np.round(rng.lognormal(4.8, 0.55, size=n), 2), 0.0)
    refunded = converted & (rng.random(n) < 0.035)
    review = np.where(
        converted,
        rng.choice([1, 2, 3, 4, 5], size=n, p=[0.07, 0.04, 0.09, 0.22, 0.58]),
        np.nan,
    )
    records.append(
        pd.DataFrame(
            {
                "assignment_id": next_ids(n, "asg"),
                "experiment_id": "exp_novelty_decay",
                "user_id": sample_users(n),
                "variant": variants,
                "assigned_at": make_timestamps(date(2018, 6, 1), days, n),
                "experiment_day": days,
                "device_type": devices,
                "customer_state": rng.choice(STATES, size=n, p=STATE_PROBS),
                "converted": converted,
                "order_value": order_val,
                "refunded": refunded,
                "review_score": review,
            }
        )
    )

    # 3. exp_simpsons_paradox (2018-04-10 .. 2018-04-23, N=8,000)
    # Overall split is exact 50/50, but device mix is skewed:
    # control is 80% mobile / 20% desktop; treatment is 20% mobile / 80% desktop.
    # Desktop converts much higher than mobile, so treatment wins overall
    # while losing inside BOTH mobile and desktop separately.
    n = 8_000
    half = n // 2
    variants = np.array(["control"] * half + ["treatment"] * half)
    ctrl_devices = rng.choice(["mobile", "desktop"], size=half, p=[0.80, 0.20])
    trt_devices = rng.choice(["mobile", "desktop"], size=half, p=[0.20, 0.80])
    devices = np.concatenate([ctrl_devices, trt_devices])
    days = rng.integers(1, 15, size=n)
    base_prob = np.where(devices == "desktop", 0.25, 0.10)
    conv_prob = np.where(variants == "treatment", base_prob - 0.015, base_prob)
    converted = rng.random(n) < conv_prob
    order_val = np.where(converted, np.round(rng.lognormal(4.85, 0.50, size=n), 2), 0.0)
    refunded = converted & (rng.random(n) < 0.03)
    review = np.where(
        converted,
        rng.choice([1, 2, 3, 4, 5], size=n, p=[0.06, 0.04, 0.09, 0.22, 0.59]),
        np.nan,
    )
    records.append(
        pd.DataFrame(
            {
                "assignment_id": next_ids(n, "asg"),
                "experiment_id": "exp_simpsons_paradox",
                "user_id": sample_users(n),
                "variant": variants,
                "assigned_at": make_timestamps(date(2018, 4, 10), days, n),
                "experiment_day": days,
                "device_type": devices,
                "customer_state": rng.choice(STATES, size=n, p=STATE_PROBS),
                "converted": converted,
                "order_value": order_val,
                "refunded": refunded,
                "review_score": review,
            }
        )
    )

    # 4. exp_guardrail_regression (2018-07-01 .. 2018-07-14, N=8,000)
    # Conversion improves (+2.5pp, significant), but refund_rate spikes and review_score drops.
    n = 8_000
    variants = np.array(["control"] * (n // 2) + ["treatment"] * (n // 2))
    rng.shuffle(variants)
    days = rng.integers(1, 15, size=n)
    devices = rng.choice(["mobile", "desktop"], size=n, p=[0.58, 0.42])
    conv_prob = np.where(variants == "treatment", 0.138, 0.110)
    converted = rng.random(n) < conv_prob
    order_val = np.where(converted, np.round(rng.lognormal(4.8, 0.55, size=n), 2), 0.0)
    refund_prob = np.where(variants == "treatment", 0.12, 0.03)
    refunded = converted & (rng.random(n) < refund_prob)
    ctrl_review = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.05, 0.03, 0.08, 0.24, 0.60])
    trt_review = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.20, 0.15, 0.18, 0.20, 0.27])
    review = np.where(
        converted,
        np.where(variants == "treatment", trt_review, ctrl_review),
        np.nan,
    )
    records.append(
        pd.DataFrame(
            {
                "assignment_id": next_ids(n, "asg"),
                "experiment_id": "exp_guardrail_regression",
                "user_id": sample_users(n),
                "variant": variants,
                "assigned_at": make_timestamps(date(2018, 7, 1), days, n),
                "experiment_day": days,
                "device_type": devices,
                "customer_state": rng.choice(STATES, size=n, p=STATE_PROBS),
                "converted": converted,
                "order_value": order_val,
                "refunded": refunded,
                "review_score": review,
            }
        )
    )

    # 5. exp_null_result (2018-08-01 .. 2018-08-14, N=6,000)
    # Clean, well-powered 50/50 test with zero true effect.
    n = 6_000
    variants = np.array(["control"] * (n // 2) + ["treatment"] * (n // 2))
    rng.shuffle(variants)
    days = rng.integers(1, 15, size=n)
    devices = rng.choice(["mobile", "desktop"], size=n, p=[0.60, 0.40])
    converted = rng.random(n) < 0.12
    order_val = np.where(converted, np.round(rng.lognormal(4.8, 0.55, size=n), 2), 0.0)
    refunded = converted & (rng.random(n) < 0.035)
    review = np.where(
        converted,
        rng.choice([1, 2, 3, 4, 5], size=n, p=[0.07, 0.04, 0.09, 0.22, 0.58]),
        np.nan,
    )
    records.append(
        pd.DataFrame(
            {
                "assignment_id": next_ids(n, "asg"),
                "experiment_id": "exp_null_result",
                "user_id": sample_users(n),
                "variant": variants,
                "assigned_at": make_timestamps(date(2018, 8, 1), days, n),
                "experiment_day": days,
                "device_type": devices,
                "customer_state": rng.choice(STATES, size=n, p=STATE_PROBS),
                "converted": converted,
                "order_value": order_val,
                "refunded": refunded,
                "review_score": review,
            }
        )
    )

    df = pd.concat(records, ignore_index=True)
    df["review_score"] = df["review_score"].astype("Int64")
    return df


def _build_app_events(
    rng: np.random.Generator,
    user_pool: list[str],
) -> pd.DataFrame:
    """Generate ~27,420 app_events rows with ios_checkout_bug and bot_outlier_spike."""
    start_date = date(2018, 4, 1)
    num_days = 153  # 2018-04-01 .. 2018-08-31
    sessions_per_day = 140
    base_n = num_days * sessions_per_day

    day_offsets = np.repeat(np.arange(num_days), sessions_per_day)
    event_dates = np.array([start_date + timedelta(days=int(d)) for d in day_offsets])
    seconds = rng.integers(0, 86_400, size=base_n)
    event_ts = [
        datetime.combine(d, datetime.min.time()) + timedelta(seconds=int(s))
        for d, s in zip(event_dates, seconds, strict=True)
    ]

    platforms = rng.choice(["ios", "android", "web"], size=base_n, p=[0.35, 0.35, 0.30])
    ios_ver = rng.choice(["4.1.0", "4.2.0"], size=base_n, p=[0.35, 0.65])
    and_ver = rng.choice(["4.1.0", "4.2.0"], size=base_n, p=[0.40, 0.60])
    app_versions = np.where(
        platforms == "ios",
        ios_ver,
        np.where(platforms == "android", and_ver, "web"),
    )
    device_types = np.where(platforms == "web", "desktop", "mobile")
    traffic_sources = rng.choice(
        ["organic", "paid_search", "email", "direct"],
        size=base_n,
        p=[0.40, 0.30, 0.15, 0.15],
    )
    checkout_started = rng.random(base_n) < 0.22

    # Scenario 6: ios_checkout_bug starting 2018-07-12 on ios 4.2.0 only.
    bug_mask = (
        (platforms == "ios")
        & (app_versions == "4.2.0")
        & (event_dates >= date(2018, 7, 12))
        & (event_dates <= date(2018, 7, 31))
    )
    completion_prob = np.where(bug_mask, 0.18, 0.64)
    checkout_completed = checkout_started & (rng.random(base_n) < completion_prob)

    base_df = pd.DataFrame(
        {
            "event_id": [f"evt_{i:06d}" for i in range(base_n)],
            "session_id": [f"sess_{i:06d}" for i in range(base_n)],
            "user_id": np.array(user_pool)[rng.integers(0, len(user_pool), size=base_n)],
            "event_ts": event_ts,
            "event_date": event_dates,
            "platform": platforms,
            "app_version": app_versions,
            "device_type": device_types,
            "traffic_source": traffic_sources,
            "customer_state": rng.choice(STATES, size=base_n, p=STATE_PROBS),
            "checkout_started": checkout_started,
            "checkout_completed": checkout_completed,
        }
    )

    # Scenario 8: bot_outlier_spike on 2018-06-18 .. 2018-06-20 (+6,000 sessions).
    bot_n = 6_000
    bot_offsets = np.repeat(np.array([0, 1, 2]), bot_n // 3)
    bot_dates = np.array([date(2018, 6, 18) + timedelta(days=int(d)) for d in bot_offsets])
    bot_seconds = rng.integers(0, 86_400, size=bot_n)
    bot_ts = [
        datetime.combine(d, datetime.min.time()) + timedelta(seconds=int(s))
        for d, s in zip(bot_dates, bot_seconds, strict=True)
    ]
    bot_started = rng.random(bot_n) < 0.02
    bot_completed = bot_started & (rng.random(bot_n) < 0.04)

    bot_df = pd.DataFrame(
        {
            "event_id": [f"evt_{base_n + i:06d}" for i in range(bot_n)],
            "session_id": [f"bot_{i:06d}" for i in range(bot_n)],
            "user_id": [f"bot_user_{i % 40:03d}" for i in range(bot_n)],
            "event_ts": bot_ts,
            "event_date": bot_dates,
            "platform": "web",
            "app_version": "web",
            "device_type": "web_other",
            "traffic_source": "promo_scraper",
            "customer_state": rng.choice(STATES, size=bot_n, p=STATE_PROBS),
            "checkout_started": bot_started,
            "checkout_completed": bot_completed,
        }
    )

    return pd.concat([base_df, bot_df], ignore_index=True)


def _build_support_tickets(
    rng: np.random.Generator,
    user_pool: list[str],
) -> pd.DataFrame:
    """Generate ~15,970 support_tickets rows with ios_checkout_bug and carrier_sla_collapse."""
    start_date = date(2018, 4, 1)
    num_days = 153
    tickets_per_day = 90
    base_n = num_days * tickets_per_day

    day_offsets = np.repeat(np.arange(num_days), tickets_per_day)
    created_dates = np.array([start_date + timedelta(days=int(d)) for d in day_offsets])
    seconds = rng.integers(0, 86_400, size=base_n)
    created_ts = [
        datetime.combine(d, datetime.min.time()) + timedelta(seconds=int(s))
        for d, s in zip(created_dates, seconds, strict=True)
    ]

    platforms = rng.choice(["ios", "android", "web"], size=base_n, p=[0.35, 0.35, 0.30])
    app_versions = np.where(
        platforms == "web",
        "web",
        rng.choice(["4.1.0", "4.2.0"], size=base_n, p=[0.38, 0.62]),
    )
    categories = rng.choice(
        [
            "shipping_delay",
            "checkout_error",
            "refund_request",
            "product_inquiry",
            "payment_issue",
        ],
        size=base_n,
        p=[0.28, 0.10, 0.22, 0.25, 0.15],
    )
    base_df = pd.DataFrame(
        {
            "ticket_id": [f"tkt_{i:06d}" for i in range(base_n)],
            "user_id": np.array(user_pool)[rng.integers(0, len(user_pool), size=base_n)],
            "created_at": created_ts,
            "created_date": created_dates,
            "category": categories,
            "platform": platforms,
            "app_version": app_versions,
            "customer_state": rng.choice(STATES, size=base_n, p=STATE_PROBS),
            "severity": rng.choice(["low", "medium", "high"], size=base_n, p=[0.40, 0.42, 0.18]),
            "resolution_hours": np.round(rng.gamma(shape=2.5, scale=8.0, size=base_n), 1),
        }
    )

    # Scenario 6: spike of checkout_error tickets for ios 4.2.0 during 2018-07-12..2018-07-31.
    ios_n = 800
    ios_days = rng.integers(0, 20, size=ios_n)
    ios_dates = np.array([date(2018, 7, 12) + timedelta(days=int(d)) for d in ios_days])
    ios_ts = [
        datetime.combine(d, datetime.min.time()) + timedelta(seconds=int(s))
        for d, s in zip(ios_dates, rng.integers(0, 86_400, size=ios_n), strict=True)
    ]
    ios_df = pd.DataFrame(
        {
            "ticket_id": [f"tkt_{base_n + i:06d}" for i in range(ios_n)],
            "user_id": np.array(user_pool)[rng.integers(0, len(user_pool), size=ios_n)],
            "created_at": ios_ts,
            "created_date": ios_dates,
            "category": "checkout_error",
            "platform": "ios",
            "app_version": "4.2.0",
            "customer_state": rng.choice(STATES, size=ios_n, p=STATE_PROBS),
            "severity": rng.choice(["low", "medium", "high"], size=ios_n, p=[0.05, 0.25, 0.70]),
            "resolution_hours": np.round(rng.gamma(shape=3.0, scale=10.0, size=ios_n), 1),
        }
    )

    # Scenario 7: carrier_sla_collapse in RJ during May 2018 (+1,400 shipping_delay tickets).
    sla_n = 1_400
    sla_days = rng.integers(0, 31, size=sla_n)
    sla_dates = np.array([date(2018, 5, 1) + timedelta(days=int(d)) for d in sla_days])
    sla_ts = [
        datetime.combine(d, datetime.min.time()) + timedelta(seconds=int(s))
        for d, s in zip(sla_dates, rng.integers(0, 86_400, size=sla_n), strict=True)
    ]
    sla_platforms = rng.choice(["ios", "android", "web"], size=sla_n, p=[0.35, 0.35, 0.30])
    sla_versions = np.where(sla_platforms == "web", "web", "4.1.0")
    sla_df = pd.DataFrame(
        {
            "ticket_id": [f"tkt_{base_n + ios_n + i:06d}" for i in range(sla_n)],
            "user_id": np.array(user_pool)[rng.integers(0, len(user_pool), size=sla_n)],
            "created_at": sla_ts,
            "created_date": sla_dates,
            "category": "shipping_delay",
            "platform": sla_platforms,
            "app_version": sla_versions,
            "customer_state": "RJ",
            "severity": rng.choice(["low", "medium", "high"], size=sla_n, p=[0.05, 0.20, 0.75]),
            "resolution_hours": np.round(rng.uniform(42.0, 96.0, size=sla_n), 1),
        }
    )

    return pd.concat([base_df, ios_df, sla_df], ignore_index=True)


def seed_anomalies(db_path: Path = DB_PATH) -> dict[str, int]:
    """Create or replace all seeded tables in the `experiments` schema."""
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(db_path)) as con:
        user_pool = _load_customer_pool(con)
        exp_df = _build_exp_assignments(rng, user_pool)
        events_df = _build_app_events(rng, user_pool)
        tickets_df = _build_support_tickets(rng, user_pool)

        con.execute("CREATE SCHEMA IF NOT EXISTS experiments;")
        for table_name, df in [
            ("exp_assignments", exp_df),
            ("app_events", events_df),
            ("support_tickets", tickets_df),
        ]:
            con.register("_tmp_df", df)
            con.execute(
                f"CREATE OR REPLACE TABLE experiments.{table_name} AS SELECT * FROM _tmp_df;"
            )
            con.unregister("_tmp_df")

        return {
            table_name: con.execute(
                f"SELECT COUNT(*) FROM experiments.{table_name}"
            ).fetchone()[0]
            for table_name in ("exp_assignments", "app_events", "support_tickets")
        }


def main() -> None:
    counts = seed_anomalies()
    print(f"\nSeeded experiments schema in: {DB_PATH}")
    print("-" * 44)
    print(f"{'Table':<30} {'Rows':>12}")
    print("-" * 44)
    for table_name, count in counts.items():
        print(f"experiments.{table_name:<18} {count:>12,}")
    print("-" * 44 + "\n")


if __name__ == "__main__":
    main()
