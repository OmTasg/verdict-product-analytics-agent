# Product Analytics Agent

An autonomous **Product Analytics & Root-Cause Investigator** built with **LangGraph**, **DuckDB**, **SciPy/NumPy**, and **Gemini**.

Instead of running a single text-to-SQL query and guessing, the agent forms testable hypotheses, executes safe read-only SQL and deterministic statistical tests in a bounded loop, saves charts, and writes a grounded executive memo strictly from verified tool outputs.

## Current Status (`v0.1-langgraph-mvp`)

- **Data Warehouse (`data/marketplace.duckdb`):**
  - `raw.*` — 9 Olist Brazilian E-Commerce tables ingested idempotently via `scripts/ingest_olist.py`
  - `analytics.*` — 6 clean star-schema SQL views (`dim_customers`, `dim_sellers`, `dim_products`, `dim_geolocation`, `fct_orders`, `fct_order_items`) with zero fan-out (`99,441` rows in `fct_orders` == `raw.orders`), documented in [docs/DATA_QUALITY.md](docs/DATA_QUALITY.md)
  - `experiments.*` — 3 deterministic synthetic tables (`exp_assignments`, `app_events`, `support_tickets`, `seed=42`) containing **8 planted analytics & experimentation traps** documented in `evals/ground_truth.json`
- **Semantic Layer (`config/metrics.yaml`):** Table grains, join keys, fan-out guidance, and 8 business metrics with SQL formulas, ambiguous terms, and caveats.
- **Deterministic Tool Suite (`src/analytics_agent/tools/`):**
  - `sql_tool.py` — `get_schema`, `get_metric_def`, and validated read-only `run_sql` (blocks DDL/DML/multi-statement SQL while allowing columns like `created_date`, caps rows at 30 with `truncated` flag)
  - `stats_tool.py` — `check_srm`, `two_proportion_ztest`, `bootstrap_diff_ci`, `mann_whitney_test`, `pareto_breakdown`, `pre_post_did`
  - `chart_tool.py` — `plot_chart` (`bar`, `line`, `horizontal_bar`) saving PNGs to `outputs/charts/`
- **LangGraph Agent (`src/analytics_agent/agent/`):**
  - 3-node state graph: `hypothesize` → `investigate` (bounded tool-calling loop with `max_steps=10`) → `synthesize` (grounded Markdown memo + JSON traces in `outputs/traces/`)
- **Tests:** 44 passing `pytest` checks (DQ, planted anomaly math, SQL safety, stats accuracy, and zero-token mocked graph tests).

## Architecture

```mermaid
flowchart TD
    Q["User Question"] --> H["Hypothesize (2-4 testable drivers)"]
    H --> I["Investigate Loop (SQL, stats, charts)"]
    I -- "tool_calls & step_count < max_steps" --> I
    I -- "done or max_steps hit" --> S["Synthesize Grounded Memo"]
```

*Planned next:* Clarify node (ambiguous terms), Critic node (evidence review loop), multi-turn memory, automated eval harness against `evals/ground_truth.json`, and Streamlit UI.

## Planted Scenarios (`experiments.*`)

| Scenario | Type | Key Trap |
| --- | --- | --- |
| `exp_checkout_srm` | A/B Test | Sample Ratio Mismatch (`p = 2.57e-5`) invalidates headline lift |
| `exp_novelty_decay` | A/B Test | +8.79pp lift on Days 1–3 decays to -1.94pp by Days 10–14 |
| `exp_simpsons_paradox` | A/B Test | +7.09pp overall, but negative inside both `mobile` and `desktop` |
| `exp_guardrail_regression` | A/B Test | +2.75pp CVR lift accompanied by refund spike & -1.26 star drop |
| `exp_null_result` | A/B Test | Clean 50/50 split with no effect (`p = 0.78`) |
| `ios_checkout_bug` | Funnel | Checkout completion collapse isolated to `ios` `4.2.0` starting 2018-07-12 |
| `carrier_sla_collapse` | Ops | 1,510 `RJ` `shipping_delay` tickets in May 2018 (avg 65.4 hrs resolution) |
| `bot_outlier_spike` | Traffic | 6,000 `web_other` / `promo_scraper` sessions (0.12% CVR) in June 2018 |

## Quickstart

### 1. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Add your GEMINI_API_KEY (and optional GEMINI_MODEL) to .env
```

### 2. Build the DuckDB Warehouse

Download the [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) CSVs into `data/raw/`, then run:

```bash
python scripts/ingest_olist.py
python scripts/build_star_schema.py
python scripts/dq_audit.py
python scripts/seed_anomalies.py
```

### 3. Run an Investigation

```bash
python scripts/run_cli.py "Analyze exp_checkout_srm and tell me if we should ship."
```

Traces are saved to `outputs/traces/` and charts to `outputs/charts/`.

### 4. Tests & Linting

```bash
pytest -v
ruff check src/ tests/ scripts/
```

All unit tests run offline with zero API tokens.

## Project Layout

```text
config/
  metrics.yaml          # Semantic layer: tables, grains, 8 metrics & caveats
docs/
  DATA_QUALITY.md       # Generated star-schema DQ audit report
evals/
  ground_truth.json     # 8 documented planted scenarios & measured numbers
scripts/
  ingest_olist.py       # Load raw Olist CSVs into DuckDB
  build_star_schema.py  # Build analytics.* SQL views
  dq_audit.py           # Automated DQ audit report generator
  seed_anomalies.py     # Seed deterministic experiments.* tables
  run_cli.py            # CLI wrapper for run_investigation()
src/analytics_agent/
  llm.py                # Gemini factory + retry helper
  tools/                # sql_tool.py, stats_tool.py, chart_tool.py
  agent/                # state.py, graph.py
tests/
  test_data_quality.py
  test_anomalies.py
  test_sql_tool.py
  test_stats_tool.py
  test_agent_graph.py
```
