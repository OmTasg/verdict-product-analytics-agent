# DESIGN.md — Autonomous Product Analytics & Root-Cause Investigator

> **Rule of Day 1:** Finish this 1-page spec *before* writing agent code. Clear specs produce way better code (both from you and from AI).

## 1. Problem Statement
Product managers and analysts regularly get open-ended questions like *"Why did customer review scores drop last month?"* or *"Should we ship this checkout experiment?"*

A basic text-to-SQL chatbot runs one query and guesses. This agent behaves like a careful product analyst: it **clarifies ambiguity, forms hypotheses, executes read-only SQL & statistical tests in a loop, critiques its own evidence, and writes a grounded executive memo.**

## 2. Target Data Source
- **Base dataset:** Olist Brazilian E-Commerce (Kaggle) — ~100k orders across 9 relational tables (`orders`, `order_items`, `customers`, `sellers`, `products`, `category_translation`, `payments`, `reviews`, `geolocation`).
- **Planted-anomaly layer (Day 3):** Synthetic `experiments` and `app_events` tables seeded deterministically (`seed=42`) with **6 documented ground-truth anomalies** (stored privately in `evals/ground_truth.json`).

## 3. Example User Questions (Scope Benchmark)
1. **Operational Root Cause:** *"On-time delivery rate dropped in Q1 2018—which regions, seller categories, or carriers drove the drop, and is it statistically significant?"*
2. **Product / Experimentation Audit:** *"Did checkout experiment `exp_01` genuinely improve conversion, or are there data quality issues (e.g., SRM, novelty effect, mobile regression)?"*
3. **Ambiguous / Follow-Up:** *"Why are customers unhappy lately?"* → Agent should surface its definition of "unhappy" (from `metrics.yaml`), investigate, and handle follow-ups like *"Now compare repeat buyers vs. one-time buyers."*

## 4. Target Architecture (LangGraph)

```mermaid
flowchart TD
    Q["User Question"] --> C["Clarify (metrics.yaml + assumptions)"]
    C --> H["Hypothesize (2-4 testable drivers)"]
    H --> I["Investigate Loop (SQL, stats, charts)"]
    I --> K{"Critic: Evidence rigorous?"}
    K -- "Weak / missing check" --> I
    K -- "Pass OR max_steps hit" --> S["Synthesize Executive Memo"]
    S --> M["User Follow-up (SQLite checkpoint)"]
    M --> C
```

## 5. Core Tools (Deterministic Python — No LLM Math)
- `get_schema()` — compact table/column descriptions
- `get_metric_def(name)` — lookup from `metrics.yaml`
- `run_sql(query)` — read-only DuckDB query with row cap & timeout
- `check_srm(control, treatment)` — Sample Ratio Mismatch chi-squared test
- `two_proportion_ztest(...)` — conversion/rate significance test
- `pareto_breakdown(...)` — top contributors explaining X% of a drop
- `compare_cohorts(...)` — segment / time-period comparison
- `plot_chart(...)` — saves chart PNG to `outputs/`

## 6. Guardrails & Gemini Quota Strategy
- **Read-only SQL:** Block `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`.
- **Hard limits:** `max_steps=8`, SQL result cap of 30 rows (aggregate in SQL).
- **Two-tier models:** Flash for routine SQL/tool loops & evals; stronger model only if needed for final synthesis.
- **Zero-token tests:** All unit tests mock LLM calls.

## 7. Open Decisions for You to Review (Day 1 Check-In)
- [ ] Pick a repo name (currently `product-analytics-agent` — want something punchier for GitHub/LinkedIn, like `trace-analyst` or `rootcause-ai`?).
- [ ] Confirm Python 3.11+ is installed locally.
- [ ] Download the Olist dataset from Kaggle before Day 2 (takes ~2 mins).
