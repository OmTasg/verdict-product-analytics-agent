# verdict

Autonomous product analytics, audited.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-verdict--yh3b.onrender.com-4F46E5?style=flat-square)](https://verdict-yh3b.onrender.com/)
[![CI](https://github.com/OmTasg/product-analytics-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/OmTasg/product-analytics-agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-111827?style=flat-square)
![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB-FFF000?style=flat-square&logo=duckdb&logoColor=black)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)

`verdict` is a LangGraph-based AI product analyst that investigates messy marketplace data using read-only DuckDB SQL, deterministic SciPy/NumPy statistical tools, an adversarial Critic node, and a pure-Python grounding checker. Unlike one-shot chatbot wrappers that guess math and skip confounders, `verdict` clarifies ambiguous questions, runs real queries and statistical tests in a loop, audits its own methodology, and streams every step into an inspectable trace.

**Live app:** [https://verdict-yh3b.onrender.com/](https://verdict-yh3b.onrender.com/) (Zero-Key Replay Demos load instantly; bring your own free Gemini API key for Live Mode.)

## Why verdict

| One-Shot Chatbot | verdict |
| --- | --- |
| Guesses math and p-values inside prose | Runs deterministic SciPy/NumPy tools (`check_srm`, z-test, bootstrap CI, Mann-Whitney U, Pareto, DiD) |
| Joins raw tables directly (risking fan-out) | Queries pre-aggregated star-schema views (`analytics.*`) with `read_only=True` SQL guardrails |
| Answers vague prompts blindly | Uses a smart-hybrid `clarify` node backed by `config/metrics.yaml` ambiguity rules |
| Trusts its first draft | Audits methodology with an adversarial Critic and checks every number against `tool_log` |

## Modes & Web UI

- **Zero-Key Replay Mode (default):** Inspect four real, curated investigation traces (`demo_traces/`) immediately with no API key required.
- **Live Mode (Bring Your Own Key):** Stream real-time LangGraph node updates and SQL tool calls over Server-Sent Events (SSE) using your own Gemini key stored only in browser `sessionStorage`.
- **Pages:** `Start Here` onboarding, `How It Works` agent walkthrough, `Data Warehouse` (full Olist schema docs + scrollable Interactive Table Explorer), `The 8 Traps` (plain-English glossary + ground truth), `Benchmarks & Evals` (Critic ablation chart + scorecards), and `About Om`.
- **Conversation management:** Multi-turn SQLite session memory (`outputs/sessions.db`) with persistent Pin, Rename, and Delete controls, light/dark themes, and collapsible live trace drawer.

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

1. **`raw.*`**: 9 untouched tables from the public Kaggle [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Sep 2016 to Oct 2018, 1.45M+ raw rows, **99,441 real orders**).
2. **`analytics.*`**: 6 clean star-schema views preventing join fan-out (`dim_customers`, `dim_sellers`, `dim_products`, `dim_geolocation`, `fct_orders` with exactly 99,441 rows, `fct_order_items` with 112,650 rows). Audited by `scripts/dq_audit.py` and documented in [docs/DATA_QUALITY.md](docs/DATA_QUALITY.md).
3. **`experiments.*`**: 3 deterministic synthetic tables (`seed=42`, ~78k rows total) adding A/B logs, app funnel events, and support tickets with **8 planted Product DS traps** documented in [evals/ground_truth.json](evals/ground_truth.json).

> **Render deployment note:** `render.yaml` runs `python scripts/seed_anomalies.py` during build so all 3 `experiments.*` tables are live and queryable with BYOK on the public site. Because the large raw Olist CSVs are gitignored, `analytics.*` tables display real 15-row samples from `demo_traces/analytics_samples.json` on Render.

### The 8 Planted Product DS Traps

| Scenario ID | Table(s) | Trap to Avoid |
| --- | --- | --- |
| `exp_checkout_srm` | `experiments.exp_assignments` | Trusting a `+2.83pp` headline lift without checking SRM (`p = 2.57e-5`) |
| `exp_novelty_decay` | `experiments.exp_assignments` | Shipping on pooled 14-day CVR without slicing by `experiment_day` (`+8.79pp` decays to `-1.94pp`) |
| `exp_simpsons_paradox` | `experiments.exp_assignments` | Trusting `+7.09pp` overall lift when treatment loses inside both `desktop` and `mobile` |
| `exp_guardrail_regression` | `experiments.exp_assignments` | Launching on `+2.75pp` CVR while ignoring refunds (`3.42%` vs. `11.11%`) and reviews (`4.42` vs. `3.16`) |
| `exp_null_result` | `experiments.exp_assignments` | Inventing a winning story from random noise (`p = 0.7842`) |
| `ios_checkout_bug` | `app_events`, `support_tickets` | Blaming all mobile traffic instead of isolating `ios` version `4.2.0` starting `2018-07-12` |
| `carrier_sla_collapse` | `experiments.support_tickets` | Treating May 2018's spike as nationwide instead of `RJ` `shipping_delay` tickets (`1,510` tickets) |
| `bot_outlier_spike` | `experiments.app_events` | Reporting a June conversion crash without filtering 6,000 `web_other` / `promo_scraper` bot sessions |

## Evaluation & Ablation Results

Evaluations run deterministically (no LLM judge) via `evals/run_eval.py`, checking required tools, expected findings, trap avoidance, and numeric grounding against `tool_log`.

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

## Repository Structure

```text
product-analytics-agent/
├── app/
│   ├── server.py              # FastAPI backend, SSE streaming, BYOK & thread CRUD
│   └── static/index.html      # Single-page web UI (Tailwind CDN, marked, Chart.js)
├── config/metrics.yaml        # Semantic layer: table grains, formulas, ambiguous terms
├── demo_traces/               # Curated zero-key replay traces + analytics_samples.json
├── docs/DATA_QUALITY.md       # Automated DQ audit report on analytics.* views
├── evals/                     # ground_truth.json, questions.json, run_eval.py, results/
├── scripts/                   # ingest_olist.py, build_star_schema.py, dq_audit.py, seed_anomalies.py, run_cli.py
├── src/analytics_agent/
│   ├── llm.py                 # Gemini factory (optional per-request api_key) + retry helper
│   ├── agent/                 # LangGraph state, graph, grounding checker, SQLite session store
│   └── tools/                 # Read-only DuckDB SQL, SciPy stats, matplotlib chart tools
├── tests/                     # 58 pytest unit & data-quality checks
├── .github/workflows/ci.yml   # Ruff + zero-token pytest on push/PR to main
└── render.yaml                # Render web service blueprint (ALLOW_SERVER_KEY=false)
```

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

## Author

Built by **Om Tasgaonkar** (Georgia Tech, B.S. Industrial & Systems Engineering - Analytics & Data Science, May 2028).

- [LinkedIn](https://linkedin.com/in/om-tasgaonkar/)
- [GitHub](https://github.com/OmTasg)
- om.tasgaonkar@gmail.com
