# verdict

Autonomous product analytics, audited.

**Live demo:** [https://verdict-yh3b.onrender.com/](https://verdict-yh3b.onrender.com/) (Zero-Key Replay Demos by default; Bring Your Own Gemini Key for Live Mode)

`verdict` is a LangGraph-based AI product analyst that investigates messy marketplace data using read-only DuckDB SQL, deterministic SciPy/NumPy statistical tools, an adversarial Critic node, and a pure-Python grounding checker. Unlike one-shot chatbot wrappers that guess math and skip confounders, `verdict` clarifies ambiguous questions, runs real queries and statistical tests in a loop, audits its own methodology, and streams every step into an inspectable trace.

## Modes

- **Zero-Key Replay Mode (default):** Browse four curated, real investigation traces (`demo_traces/`) immediately with no API key required.
- **Live Mode (Bring Your Own Key):** Ask new questions over the warehouse using your own Gemini API key sent per request via `X-Gemini-API-Key` and stored only in browser `sessionStorage` (cleared when the tab closes).

## Architecture

```mermaid
flowchart LR
    A["Raw Olist CSVs (9 tables)"] --> B["DuckDB Star Schema (analytics.* & experiments.*)"]
    B --> C["Tools & Semantic Layer (config/metrics.yaml, SQL, SciPy)"]
    C --> D["LangGraph Agent (Clarify, Hypothesize, Investigate, Critic, Synthesize)"]
    D --> E["FastAPI UI (SSE streaming, Replay, BYOK) & Evals"]
```

## Data Layer

The warehouse (`data/marketplace.duckdb`) contains three schemas built by idempotent Python scripts:

1. **`raw.*`**: 9 untouched tables from the public Kaggle Brazilian E-Commerce dataset by Olist (Sep 2016 to Oct 2018, 1.45M+ raw rows, **99,441 real orders**).
2. **`analytics.*`**: 6 clean star-schema views engineered to prevent join fan-out (`dim_customers`, `dim_sellers`, `dim_products`, `dim_geolocation`, `fct_orders` with exactly 99,441 rows, `fct_order_items` with 112,650 rows). Validated by `scripts/dq_audit.py` and documented in [docs/DATA_QUALITY.md](docs/DATA_QUALITY.md).
3. **`experiments.*`**: 3 deterministic synthetic tables (`seed=42`) adding A/B logs, app funnel events, and support tickets with **8 planted Product DS traps** documented in [evals/ground_truth.json](evals/ground_truth.json): SRM, novelty decay, Simpson's paradox, guardrail regression, null result, iOS 4.2.0 checkout crash, RJ carrier SLA outage, and a `promo_scraper` bot spike.

## Evaluation & Ablation Results

Evaluations run deterministically (no LLM judge) via `evals/run_eval.py`, checking tool usage, expected findings, trap avoidance, and numeric grounding against `tool_log`.

### Critic ON vs. Critic OFF Ablation (8 Planted Traps)

| Config | Report | Pass Rate | Avg Steps | Avg Critic Rounds | Avg Grounding | Avg Latency |
| --- | --- | --- | --- | --- | --- | --- |
| **Critic ON** | `eval_20261227_174233.json` | 7/8 (87.5%) | 9.38 | 1.38 | 96.8% | 34.9s |
| **Critic OFF** | `eval_20261227_174850.json` | 7/8 (87.5%) | 9.12 | 0.00 | 99.7% | 34.4s |

Both configurations hit a 7/8 (87.5%) ceiling on the original 8-scenario suite because strong semantic guardrails and pure-Python SciPy tools already eliminated most naive errors, while both missed the same cross-table check on `ios_checkout_bug`. Harder denominator audits (like `refund_rate` filtered to converted orders) are where the adversarial Critic catches real methodology bugs with minimal latency overhead.

### 4 Real Olist Benchmarks

Alongside the 8 synthetic traps, `evals/questions.json` includes 4 real-world Olist benchmark questions:

- **Repeat-buyer rate:** `3.12%` (2,997 unique repeat buyers), using `customer_unique_id` instead of Olist's per-order `customer_id`.
- **Late vs. on-time reviews:** `-1.73` star drop on late deliveries (`4.29` on-time vs. `2.56` late), calling out skewed delivery times.
- **Late-delivery Pareto:** Uses `pareto_breakdown` to isolate the customer states (led by `SP`, `RJ`, `MG`) driving roughly 80% of late orders.
- **Delivered AOV:** `$159.83` across 96,478 delivered orders, explicitly separating item subtotal (`$137.04`) from freight.

### Key Trace-Driven Fixes

Reviewing saved JSON traces surfaced three concrete failure modes that were fixed in `src/analytics_agent/agent/graph.py`:

- **Eliminated `db_path` tool leakage:** Wrapped `get_schema`, `get_metric_def`, and `run_sql` so the LLM never sees internal path arguments, and injected schema context directly into step 1 of `investigate`.
- **Fixed Critic step-budget skips and rubber-stamping:** Decoupled Critic triggering from `max_steps` with a follow-up query cushion, and tightened the Critic prompt to require converted-order checks on A/B tests.
- **Caught wrong `refund_rate` denominator:** Dividing refunds across all 4,000 assigned users masked the true severity; filtering with `FILTER (WHERE converted)` surfaced the real rates on `exp_guardrail_regression` (`3.42%` control vs. `11.11%` treatment).

## Quickstart

### 1. Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Build the Local Warehouse (Optional for Live Mode)

Place the Kaggle Olist CSVs in `data/raw/`, then run:

```bash
python scripts/ingest_olist.py
python scripts/build_star_schema.py
python scripts/dq_audit.py
python scripts/seed_anomalies.py
```

### 3. Run the Web UI

```bash
cp .env.example .env  # optional for local Live Mode; Replay Mode needs no key
uvicorn app.server:app --reload --port 8000
```

Open `http://127.0.0.1:8000` to land on **Start Here**, browse **Replay Demos**, inspect **Data Warehouse**, explore **The 8 Traps**, or switch to **Live Mode**.

### 4. Run the CLI

```bash
python scripts/run_cli.py "Should we ship the recommendation widget in exp_guardrail_regression?"
python scripts/run_cli.py --interactive "Why are customers unhappy lately?"
python scripts/run_cli.py --thread demo1 "Check support tickets for that July 2018 iOS 4.2.0 drop."
python scripts/run_cli.py --no-critic "Analyze exp_null_result."
```

## Testing & CI

```bash
ruff check src/ app/server.py scripts/ tests/ evals/
pytest -q
```

GitHub Actions (`.github/workflows/ci.yml`) runs Ruff and the zero-token pure-Python test suite (`test_stats_tool.py`, `test_agent_graph.py`, `test_critic_and_grounding.py`, `test_session_store.py`) on pushes and pull requests to `main`.

## BYOK Security Note

On public deployments (including `render.yaml`), `ALLOW_SERVER_KEY` is set to `"false"` so no server-side Gemini key is exposed or billable to visitors. When a visitor enters a Gemini API key in Live Mode, it is stored solely in the browser tab's temporary `sessionStorage`, sent per request over HTTPS via `X-Gemini-API-Key`, never written to SQLite (`outputs/sessions.db`), never written to saved JSON traces, and redacted from error responses. Use a free-tier, revocable key from Google AI Studio and do not submit confidential data.
