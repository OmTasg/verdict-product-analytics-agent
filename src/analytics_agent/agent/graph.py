"""LangGraph v0.2 Product Analytics Agent with Adversarial Critic & Grounding Check."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from analytics_agent.agent.grounding import check_memo_grounding
from analytics_agent.agent.session_store import (
    DEFAULT_SESSIONS_DB,
    load_thread_context,
    save_turn,
)
from analytics_agent.agent.state import InvestigationState
from analytics_agent.llm import get_chat_model, invoke_with_retry
from analytics_agent.tools import (
    DEFAULT_METRICS_PATH,
    bootstrap_diff_ci,
    check_srm,
    mann_whitney_test,
    pareto_breakdown,
    plot_chart,
    pre_post_did,
    two_proportion_ztest,
)
from analytics_agent.tools import (
    get_metric_def as _get_metric_def,
)
from analytics_agent.tools import (
    get_schema as _get_schema,
)
from analytics_agent.tools import (
    run_sql as _run_sql,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACES_DIR = PROJECT_ROOT / "outputs" / "traces"


class ClarifyResult(BaseModel):
    """Structured output emitted by the smart-hybrid clarify node."""

    needs_clarification: bool = Field(
        default=False,
        description=(
            "True only when the question is genuinely open-ended with multiple "
            "conflicting interpretations."
        ),
    )
    clarifying_question: str = Field(
        default="",
        description="One concise clarifying question when needs_clarification is True.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit metric and scope assumptions used when proceeding.",
    )


class CriticVerdict(BaseModel):
    """Structured verdict emitted by the adversarial statistical critic node."""

    passed: bool = Field(description="True only if evidence meets all rigor checks.")
    issues: list[str] = Field(
        default_factory=list,
        description="Specific methodological or statistical gaps found.",
    )
    required_next_checks: list[str] = Field(
        default_factory=list,
        description="Concrete SQL or stats tool calls required before synthesis.",
    )


def get_schema() -> str:
    """Return a compact schema summary of analytics.* and experiments.* tables and columns."""
    return _get_schema()


def get_metric_def(metric_name: str) -> dict[str, Any]:
    """Look up a business metric definition, SQL formula, and caveats from config/metrics.yaml."""
    return _get_metric_def(metric_name)


def run_sql(query: str, max_rows: int = 30) -> dict[str, Any]:
    """Execute a read-only SQL query against the warehouse DuckDB database."""
    return _run_sql(query, max_rows=max_rows)


TOOLS: list[Callable[..., Any]] = [
    get_schema,
    get_metric_def,
    run_sql,
    check_srm,
    two_proportion_ztest,
    bootstrap_diff_ci,
    mann_whitney_test,
    pareto_breakdown,
    pre_post_did,
    plot_chart,
]
TOOL_MAP: dict[str, Callable[..., Any]] = {fn.__name__: fn for fn in TOOLS}


def _load_metrics_guidance(metrics_path: Path = DEFAULT_METRICS_PATH) -> str:
    """Load concise semantic-layer guidance bullets from config/metrics.yaml."""
    if not metrics_path.exists():
        return ""
    data = yaml.safe_load(metrics_path.read_text(encoding="utf-8")) or {}
    guidance = data.get("guidance", [])
    metrics = sorted((data.get("metrics") or {}).keys())
    lines = [f"- {item}" for item in guidance]
    if metrics:
        lines.append(f"- Defined metrics: {', '.join(metrics)}")
    return "\n".join(lines)


def _load_ambiguous_terms(metrics_path: Path = DEFAULT_METRICS_PATH) -> str:
    """Load ambiguous metric terms and defaults from config/metrics.yaml."""
    if not metrics_path.exists():
        return ""
    data = yaml.safe_load(metrics_path.read_text(encoding="utf-8")) or {}
    metrics: dict[str, Any] = data.get("metrics") or {}
    lines: list[str] = []
    for name, info in sorted(metrics.items()):
        terms = ", ".join(info.get("ambiguous_terms") or [])
        note = info.get("numerator_denominator_note", "")
        if terms:
            lines.append(f"- {name} (terms: {terms}): {note}")
    return "\n".join(lines)


def _load_compact_metrics_table(metrics_path: Path = DEFAULT_METRICS_PATH) -> str:
    """Format all defined metrics into a compact prompt table (~10 lines)."""
    if not metrics_path.exists():
        return ""
    data = yaml.safe_load(metrics_path.read_text(encoding="utf-8")) or {}
    metrics: dict[str, Any] = data.get("metrics") or {}
    if not metrics:
        return ""
    lines = ["metric_name | table | formula_sql | key caveat", "--- | --- | --- | ---"]
    for name in sorted(metrics):
        info = metrics[name] or {}
        table = str(info.get("table") or "")
        formula = str(info.get("formula_sql") or "")
        caveats = info.get("caveats") or []
        key_caveat = str(caveats[0]) if caveats else ""
        lines.append(f"{name} | {table} | {formula} | {key_caveat}")
    return "\n".join(lines)


def _message_text(message: BaseMessage) -> str:
    """Extract plain text from a LangChain message regardless of content shape."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts).strip()
    return str(content).strip()


def _summarize_tool_intent(tool_name: str, tool_args: dict[str, Any]) -> str:
    """Build a specific, informative 1-2 sentence explanation of what a tool call checks."""
    if tool_name == "run_sql":
        sql = str(tool_args.get("query") or "")
        low = re.sub(r"\s+", " ", sql.lower()).strip()

        table_hit = re.search(r"\b((?:analytics|experiments|raw)\.[a-z_]+)\b", low)
        target = f"`{table_hit.group(1)}`" if table_hit else "the warehouse"

        exp_hit = re.search(r"\b(exp_(?!assignments\b)[a-z_]+)\b", low)
        exp_note = f" for `{exp_hit.group(1)}`" if exp_hit else ""

        group_hit = re.search(
            r"\bgroup\s+by\s+([a-z0-9_.,\s()'\"]+?)(\s+(?:having|order\s+by|limit|union|;)|$)",
            low,
        )
        group_cols = ""
        if group_hit:
            raw_grp = re.sub(r"\s+", " ", group_hit.group(1)).strip(" ,")
            if raw_grp and len(raw_grp) <= 48:
                group_cols = f" grouped by `{raw_grp}`"

        purposes: list[str] = []
        if "device_type" in low and "group by" in low:
            purposes.append(
                "test for Simpson's paradox by checking if variant performance holds "
                "within each device separately"
            )
        if "experiment_day" in low:
            purposes.append(
                "check for novelty decay or time trends across the experiment window"
            )
        if "refund" in low and "converted" in low:
            purposes.append(
                "audit the refund_rate guardrail properly filtered to converted orders only"
            )
        elif "refund" in low:
            purposes.append("inspect refund counts and rates")
        if "review_score" in low:
            purposes.append("measure customer review_score impact")
        if "app_version" in low or "platform" in low:
            purposes.append("isolate regressions by platform and app_version")
        if "promo_scraper" in low or "web_other" in low:
            purposes.append("check or filter out synthetic `promo_scraper` bot traffic")
        if "customer_unique_id" in low:
            purposes.append("count true unique buyers using `customer_unique_id`")
        if "is_late" in low or "delivery_days" in low:
            purposes.append("evaluate late-delivery rates and delivery-time distribution")
        if "checkout" in low and "app_events" in low:
            purposes.append("measure checkout funnel completion rate")
        if "ticket" in low or "resolution_hours" in low:
            purposes.append("inspect support ticket volume and resolution hours")
        if "variant" in low and "count(" in low and not purposes:
            purposes.append(
                "compare variant sample sizes (needed for the SRM check) and baseline "
                "conversion rates"
            )
        if "product_category" in low or "category" in low:
            purposes.append("compare performance across product categories")
        if "state" in low and "group by" in low and not purposes:
            purposes.append("break down metrics geographically by state")
        if "median" in low or "percentile" in low:
            purposes.append("check medians/percentiles alongside averages to account for skew")
        if "order by" in low and "limit" in low and not purposes:
            purposes.append("rank the top or bottom contributors")

        if purposes:
            detail = "; ".join(purposes[:2])
            return f"Querying {target}{exp_note}{group_cols} to {detail}."

        metrics_found: list[str] = []
        if "avg(" in low:
            metrics_found.append("averages")
        if "sum(" in low:
            metrics_found.append("totals")
        if "count(" in low:
            metrics_found.append("row counts")
        metric_phrase = (
            f"compute {' and '.join(metrics_found)}"
            if metrics_found
            else "gather supporting rows"
        )
        return f"Querying {target}{exp_note}{group_cols} to {metric_phrase} for this hypothesis."

    if tool_name == "check_srm":
        c_n = tool_args.get("control_n")
        t_n = tool_args.get("treatment_n")
        exp = tool_args.get("expected_control_share", 0.5)
        if c_n is not None and t_n is not None:
            return (
                f"Running a chi-squared SRM check (`{c_n}` control vs. `{t_n}` treatment, "
                f"expected share `{exp}`) to verify randomization integrity before trusting "
                "any headline conversion lift."
            )
        return "Running chi-squared SRM check to verify variant split integrity."
    if tool_name == "two_proportion_ztest":
        cc = tool_args.get("control_conv")
        cn = tool_args.get("control_n")
        tc = tool_args.get("treatment_conv")
        tn = tool_args.get("treatment_n")
        if None not in (cc, cn, tc, tn):
            return (
                f"Running a pooled two-proportion z-test (`{cc}/{cn}` vs. `{tc}/{tn}`) "
                "to compute the exact lift, 95% confidence interval, and p-value."
            )
        return (
            "Running a pooled two-proportion z-test to check whether the observed "
            "rate difference is statistically significant."
        )
    if tool_name == "bootstrap_diff_ci":
        return (
            "Computing a deterministic bootstrap 95% confidence interval for the mean "
            "difference, safe for skewed metrics like revenue or delivery days."
        )
    if tool_name == "mann_whitney_test":
        return (
            "Running a non-parametric Mann-Whitney U test to compare skewed "
            "distributions (like review scores or delivery days) without assuming normality."
        )
    if tool_name == "pareto_breakdown":
        return (
            "Ranking contributors descending by share and cumulative share to identify "
            "the vital few items driving ~80% of the total."
        )
    if tool_name == "pre_post_did":
        return (
            "Calculating Difference-in-Differences (treatment delta minus control delta) "
            "to isolate the true shift from background seasonality."
        )
    if tool_name == "get_metric_def":
        metric = tool_args.get("metric_name", "")
        return (
            f"Checking the canonical SQL formula, numerator/denominator rule, and caveats "
            f"for `{metric}` in `config/metrics.yaml` so we don't miscompute the metric."
        )
    if tool_name == "get_schema":
        return (
            "Inspecting available `analytics.*` and `experiments.*` views, tables, "
            "and column types before writing SQL."
        )
    if tool_name == "plot_chart":
        title = tool_args.get("title", "comparison")
        ctype = tool_args.get("chart_type", "bar")
        return (
            f"Generating a `{ctype}` chart ({title}) from the verified numbers so the "
            "key comparison is immediately readable."
        )
    return f"Executing `{tool_name}` to verify the next step of the analysis."


def _parse_hypotheses(text: str) -> list[str]:
    """Parse 2-4 concise bullet/numbered hypotheses, joining wrapped continuation lines."""
    bullet_re = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")
    items: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if bullet_re.match(raw):
            items.append(bullet_re.sub("", raw).strip())
        elif items:
            items[-1] = f"{items[-1]} {stripped}"
        else:
            items.append(stripped)
    return items[:4] if items else ([text.strip()] if text.strip() else [])


_TITLE_PREFIX_RE = re.compile(
    r"^(?:(?:please|hey|hi)\s+)?"
    r"(?:can you|could you|would you|should we|do we|did we|tell me|show me|"
    r"what is|what are|what was|what were|why did|why are|why is|how did|how does|"
    r"how strongly does|analyze|evaluate|investigate|check|explain|compare)\s+",
    re.IGNORECASE,
)
_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "our", "in", "on", "of", "for", "to", "and", "or", "is", "are"}
)


def make_trace_title(question: str, max_chars: int = 42) -> str:
    """Create a concise human-readable Title Case label from a question (zero LLM tokens)."""
    first_line = question.strip().splitlines()[0] if question.strip() else "Investigation"
    text = re.sub(r"[?!.,:;\"']+", " ", first_line).strip()
    for _ in range(2):
        stripped = _TITLE_PREFIX_RE.sub("", text).strip()
        if stripped == text:
            break
        text = stripped
    words = [w for w in text.split() if w]
    if not words:
        return "Investigation"

    kept = words[:7]
    while len(kept) > 2 and kept[-1].lower() in _TITLE_STOPWORDS:
        kept.pop()

    formatted: list[str] = []
    for idx, word in enumerate(kept):
        if "_" in word or any(ch.isdigit() for ch in word) or word.isupper():
            formatted.append(word)
        elif idx > 0 and word.lower() in _TITLE_STOPWORDS:
            formatted.append(word.lower())
        else:
            formatted.append(word[:1].upper() + word[1:])

    title = " ".join(formatted)
    if len(title) > max_chars:
        trimmed = title[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;-")
        title = f"{trimmed or title[: max_chars - 1]}…"
    return title


def _compact_output(output: Any, max_chars: int = 2000) -> Any:
    """Keep tool outputs compact in tool_log while preserving structured data."""
    try:
        serialized = json.dumps(output, default=str)
    except TypeError:
        serialized = str(output)
    if len(serialized) <= max_chars:
        return output
    return {"truncated_preview": serialized[:max_chars] + "..."}


def _prior_context_block(state: InvestigationState) -> str:
    ctx = (state.get("prior_context") or "").strip()
    return f"Prior Conversation Context:\n{ctx}\n\n" if ctx else ""


def build_graph(
    model: Any | None = None,
    *,
    enable_critic: bool = True,
    auto_clarify: bool = True,
    api_key: str | None = None,
) -> CompiledStateGraph:
    """Compile the LangGraph investigation workflow.

    Accepts an optional injected chat model (for zero-API-token unit tests),
    `enable_critic` for Critic ON vs. OFF ablations, `auto_clarify` to
    proceed using assumptions (True) or return a clarifying question (False),
    and an optional per-request `api_key` (never persisted to state or traces).
    """
    chat_model = model if model is not None else get_chat_model(api_key=api_key)
    bound_model = chat_model.bind_tools(TOOLS)
    clarify_model = chat_model.with_structured_output(ClarifyResult)
    critic_model = (
        chat_model.with_structured_output(CriticVerdict) if enable_critic else None
    )

    def clarify_node(state: InvestigationState) -> dict[str, Any]:
        ambiguous_guide = _load_ambiguous_terms()
        prompt = [
            SystemMessage(
                content=(
                    "You are a senior product analyst checking whether a user question is clear "
                    "enough to investigate immediately.\n"
                    "Rules:\n"
                    "1. For minor ambiguity with a clear default in metrics.yaml (e.g., 'late', "
                    "'AOV', 'repeat'), set needs_clarification=False and list the explicit "
                    "assumption(s).\n"
                    "2. ONLY set needs_clarification=True when the question is genuinely "
                    "open-ended with multiple conflicting interpretations (e.g., 'why are "
                    "customers unhappy lately?'), and provide 1 concise clarifying question.\n"
                    "3. Always list any scope/metric assumptions you are making."
                )
            ),
            HumanMessage(
                content=(
                    f"{_prior_context_block(state)}"
                    f"Question: {state['question']}\n\n"
                    f"Metrics & Ambiguous Terms:\n{ambiguous_guide}"
                )
            ),
        ]
        result: ClarifyResult = invoke_with_retry(lambda: clarify_model.invoke(prompt))
        return {
            "needs_clarification": bool(result.needs_clarification),
            "clarifying_question": result.clarifying_question.strip(),
            "assumptions": list(result.assumptions or []),
        }

    def after_clarify(state: InvestigationState) -> str:
        if not auto_clarify and state.get("needs_clarification"):
            return END
        return "hypothesize"

    def hypothesize_node(state: InvestigationState) -> dict[str, Any]:
        schema_summary = _get_schema()
        guidance = _load_metrics_guidance()
        assumptions_text = "\n".join(f"- {a}" for a in state.get("assumptions") or []) or "None"
        prompt = [
            SystemMessage(
                content=(
                    "You are a senior product analytics investigator. "
                    "Given the database schema, guidance, assumptions, and user question, "
                    "list 2 to 4 concise, testable hypotheses—one per line, no preamble."
                )
            ),
            HumanMessage(
                content=(
                    f"{_prior_context_block(state)}"
                    f"Question: {state['question']}\n\n"
                    f"Assumptions:\n{assumptions_text}\n\n"
                    f"Semantic Guidance:\n{guidance}\n\n"
                    f"Available Schema:\n{schema_summary}"
                )
            ),
        ]
        response = invoke_with_retry(lambda: chat_model.invoke(prompt))
        hypotheses = _parse_hypotheses(_message_text(response))
        return {"hypotheses": hypotheses}

    def investigate_node(state: InvestigationState) -> dict[str, Any]:
        messages: list[BaseMessage] = list(state.get("messages") or [])
        if not messages:
            hyp_text = "\n".join(f"- {h}" for h in state.get("hypotheses", []))
            assumptions_text = "\n".join(f"- {a}" for a in state.get("assumptions") or []) or "None"
            guidance = _load_metrics_guidance()
            compact_metrics = _load_compact_metrics_table()
            schema_summary = _get_schema()
            messages = [
                SystemMessage(
                    content=(
                        "You are an autonomous product analytics investigator using DuckDB.\n"
                        "Rules:\n"
                        "1. Prefer analytics.* views over raw.* tables.\n"
                        "2. Always run check_srm before trusting A/B experiment lift.\n"
                        "3. Check novelty (experiment_day), Simpson's paradox (device_type), "
                        "and guardrails (refund_rate, review_score) for experiments.\n"
                        "4. ONLY when analyzing experiments.app_events (never join "
                        "exp_assignments to app_events during A/B test readouts), filter bot "
                        "traffic (device_type='web_other' AND traffic_source='promo_scraper') "
                        "and slice by platform + app_version.\n"
                        "5. Canonical formulas for all 8 defined metrics are already provided "
                        "below — do not call get_metric_def unless you need full extra details.\n"
                        "6. Remember refund_rate and avg_review_score on "
                        "experiments.exp_assignments MUST filter to converted orders "
                        "(FILTER (WHERE converted)).\n"
                        "7. NEVER invent or fabricate sample arrays to pass into "
                        "mann_whitney_test or bootstrap_diff_ci. Only pass real values retrieved "
                        "from SQL (otherwise use SQL aggregations like AVG/MEDIAN or "
                        "two_proportion_ztest on counts).\n"
                        "8. When checking which items/states/categories explain ~80% of a metric, "
                        "call pareto_breakdown with the SQL output.\n"
                        "9. For any comparison across variants, segments, categories, states, or "
                        "time periods, call plot_chart ONCE with the single most telling visual "
                        "(e.g., split counts, conversion vs. refund rate, monthly trend, or top "
                        "states). Only skip plot_chart for simple single-number lookups.\n"
                        "10. Use only verified numbers from tool outputs; stop calling tools "
                        "once you have enough evidence.\n"
                        "11. Alongside every tool call (or batch of calls), write 1–2 concise "
                        "plain-English sentences explaining WHY you are running it, which "
                        "hypothesis or confounder it tests, and what signal you are checking "
                        "(no markdown headers).\n\n"
                        f"Guidance:\n{guidance}"
                    )
                ),
                HumanMessage(
                    content=(
                        f"{_prior_context_block(state)}"
                        f"Question: {state['question']}\n\n"
                        f"Explicit Assumptions:\n{assumptions_text}\n\n"
                        f"Hypotheses to test:\n{hyp_text}\n\n"
                        f"Available Schema:\n{schema_summary}\n\n"
                        f"Canonical Metrics (config/metrics.yaml):\n{compact_metrics}\n\n"
                        "Use the tools to investigate thoroughly."
                    )
                ),
            ]
            initial_messages = list(messages)
        else:
            initial_messages = []

        ai_msg: AIMessage = invoke_with_retry(lambda: bound_model.invoke(messages))
        new_messages: list[BaseMessage] = [*initial_messages, ai_msg]
        tool_log = list(state.get("tool_log") or [])
        chart_paths = list(state.get("chart_paths") or [])
        step_count = int(state.get("step_count") or 0)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if tool_calls:
            step_count += 1
            raw_rationale = re.sub(r"\s+", " ", _message_text(ai_msg)).strip()
            if len(raw_rationale) > 320:
                raw_rationale = raw_rationale[:317].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
            for idx, tc in enumerate(tool_calls):
                tool_name = tc.get("name", "")
                tool_args = tc.get("args") or {}
                call_id = tc.get("id") or f"call_{step_count}_{idx}"
                fn = TOOL_MAP.get(tool_name)
                t0 = time.perf_counter()
                if fn is None:
                    result: Any = {"ok": False, "error": f"Unknown tool '{tool_name}'."}
                else:
                    try:
                        result = fn(**tool_args)
                    except Exception as exc:  # noqa: BLE001 - surface tool errors to model
                        result = {"ok": False, "error": str(exc)}
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                # Share the model's rationale on the first tool call of a batch;
                # fall back to a specific tool-derived summary so every step has context.
                if raw_rationale and idx == 0:
                    rationale = raw_rationale
                    rationale_source = "agent"
                else:
                    rationale = _summarize_tool_intent(tool_name, tool_args)
                    rationale_source = "auto"

                tool_log.append(
                    {
                        "step": step_count,
                        "tool": tool_name,
                        "rationale": rationale,
                        "rationale_source": rationale_source,
                        "args": tool_args,
                        "output": _compact_output(result),
                        "latency_ms": latency_ms,
                    }
                )
                if (
                    tool_name == "plot_chart"
                    and isinstance(result, dict)
                    and result.get("ok")
                    and result.get("chart_path")
                ):
                    chart_paths.append(str(result["chart_path"]))

                new_messages.append(
                    ToolMessage(
                        content=json.dumps(result, default=str),
                        tool_call_id=call_id,
                        name=tool_name,
                    )
                )

        return {
            "messages": new_messages,
            "tool_log": tool_log,
            "chart_paths": chart_paths,
            "step_count": step_count,
        }

    def critic_node(state: InvestigationState) -> dict[str, Any]:
        assert critic_model is not None
        evidence_json = json.dumps(state.get("tool_log") or [], indent=2, default=str)
        prompt = [
            SystemMessage(
                content=(
                    "You are an adversarial statistical reviewer auditing a junior analyst's "
                    "investigation log before an executive memo is written. Be strict and check:\n"
                    "1) Rate/denominator accuracy vs config/metrics.yaml: for ANY A/B test "
                    "question on exp_assignments, set passed=False if tool_log never queried "
                    "refunded AND review_score filtered to converted orders (e.g., "
                    "FILTER (WHERE converted) or WHERE converted).\n"
                    "2) Real tool calls used (check_srm, two_proportion_ztest) rather than "
                    "guessed or mental math.\n"
                    "3) All claims are grounded in tool_log evidence.\n"
                    "4) Confounders checked (device_type for Simpson's paradox, experiment_day "
                    "for novelty, guardrails, platform/app_version, and promo_scraper bots).\n"
                    "5) No claiming a win when p >= 0.05.\n"
                    "Set passed=True only when no critical checks are missing."
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {state['question']}\n\n"
                    f"Tool Log Evidence:\n{evidence_json}"
                )
            ),
        ]
        verdict: CriticVerdict = invoke_with_retry(lambda: critic_model.invoke(prompt))
        verdict_dict = verdict.model_dump()
        critic_rounds = int(state.get("critic_rounds") or 0) + 1
        updates: dict[str, Any] = {
            "critic_verdict": verdict_dict,
            "critic_rounds": critic_rounds,
        }

        if (
            not verdict.passed
            and critic_rounds < int(state.get("max_critic_rounds") or 2)
            and int(state.get("step_count") or 0) < int(state.get("max_steps") or 10) + 4
        ):
            issues_txt = "\n".join(f"- {item}" for item in verdict.issues) or "- None listed"
            checks_txt = (
                "\n".join(f"- {item}" for item in verdict.required_next_checks)
                or "- Re-check key segments and statistical tests."
            )
            updates["messages"] = [
                HumanMessage(
                    content=(
                        "Adversarial Critic flagged gaps in your investigation. "
                        "Run the required checks before concluding:\n"
                        f"Issues:\n{issues_txt}\n\n"
                        f"Required next checks:\n{checks_txt}"
                    )
                )
            ]
        return updates

    def after_investigate(state: InvestigationState) -> str:
        messages = state.get("messages") or []
        last_msg = messages[-1] if messages else None
        step_count = int(state.get("step_count") or 0)
        max_steps = int(state.get("max_steps") or 10)
        if isinstance(last_msg, ToolMessage) and step_count < max_steps:
            return "investigate"
        if (
            enable_critic
            and int(state.get("critic_rounds") or 0) < int(state.get("max_critic_rounds") or 2)
        ):
            return "critic"
        return "synthesize"

    def after_critic(state: InvestigationState) -> str:
        verdict = state.get("critic_verdict") or {}
        if (
            not verdict.get("passed", True)
            and int(state.get("critic_rounds") or 0) < int(state.get("max_critic_rounds") or 2)
            and int(state.get("step_count") or 0) < int(state.get("max_steps") or 10) + 4
        ):
            return "investigate"
        return "synthesize"

    def synthesize_node(state: InvestigationState) -> dict[str, Any]:
        tool_log = state.get("tool_log") or []
        indexed_tool_log = [
            {"index": idx + 1, **entry} for idx, entry in enumerate(tool_log)
        ]
        evidence_json = json.dumps(indexed_tool_log, indent=2, default=str)
        assumptions_text = "\n".join(f"- {a}" for a in state.get("assumptions") or []) or "None"
        hyp_text = "\n".join(f"- {h}" for h in state.get("hypotheses", []))
        charts_text = "\n".join(f"- {p}" for p in state.get("chart_paths", [])) or "None"
        prompt = [
            SystemMessage(
                content=(
                    "You are a senior product analytics lead writing a balanced, crisp "
                    "executive memo (~200-280 words total, zero repetition).\n"
                    "STRICT GROUNDING RULE: Cite ONLY numbers, SQL, and facts that appear "
                    "verbatim in the tool_log evidence below. Do NOT invent numbers.\n"
                    "INLINE STEP CITATION RULE: Every tool call in tool_log has a 1-based index "
                    "(\"index\": 1, 2, 3, ...). Cite the exact supporting step(s) inline using "
                    "bracketed tags like [#2] or [#4] right after key claims in `## Verdict` and "
                    "`## What We Found` so readers can click directly to the underlying SQL query "
                    "or test output.\n"
                    "ANTI-REPETITION RULE: Do not repeat the exact same prose sentence across "
                    "sections. Cite only real numbers from tool_log. Keep prose plain and direct, "
                    "with no filler phrases like \"standard statistical inferences\".\n"
                    "Formatting rules:\n"
                    "- Round percentages to 2 decimal places (e.g., 41.38%, not "
                    "0.41379310344827586) and decimals/scores/days to 2-3 decimals "
                    "(e.g., 4.29, 21.32 days).\n"
                    "- Use clean plain Unicode/text for stats (e.g., p = 0.00003, chi² = 0.0). "
                    "NO LaTeX $...$ math syntax, NO raw SQL code blocks, NO em dashes.\n"
                    "Structure your Markdown memo with these exact 4 sections:\n"
                    "## Verdict\n"
                    "1 bold decision line + 1-2 plain-English sentences explaining the answer "
                    "(mention key terms like SRM, Simpson's paradox, or not statistically "
                    "significant cleanly once, with [#N] citations).\n"
                    "## What We Found\n"
                    "2-3 tight bullets explaining the root cause, confounders checked, and why "
                    "it matters in plain English, with inline [#N] citations.\n"
                    "## Key Numbers\n"
                    "ONE compact Markdown table (max 5-6 rows, cleanly rounded, plain Unicode "
                    "stats, no LaTeX, no raw SQL).\n"
                    "## Next Steps\n"
                    "2-3 concrete one-line actions, plus 1 concise caveat line if assumptions "
                    "were made."
                )
            ),
            HumanMessage(
                content=(
                    f"{_prior_context_block(state)}"
                    f"Question: {state['question']}\n\n"
                    f"Assumptions (add 1 concise caveat line under Next Steps if relevant):\n"
                    f"{assumptions_text}\n\n"
                    f"Hypotheses:\n{hyp_text}\n\n"
                    f"Charts Generated:\n{charts_text}\n\n"
                    f"Tool Log Evidence (source of truth, 1-based index):\n{evidence_json}"
                )
            ),
        ]
        response = invoke_with_retry(lambda: chat_model.invoke(prompt))
        memo = _message_text(response)
        grounding_report = check_memo_grounding(memo, tool_log)
        return {
            "final_memo": memo,
            "grounding_report": grounding_report,
        }

    workflow = StateGraph(InvestigationState)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("hypothesize", hypothesize_node)
    workflow.add_node("investigate", investigate_node)
    if enable_critic:
        workflow.add_node("critic", critic_node)
    workflow.add_node("synthesize", synthesize_node)

    workflow.add_edge(START, "clarify")
    workflow.add_conditional_edges(
        "clarify",
        after_clarify,
        {"hypothesize": "hypothesize", END: END},
    )
    workflow.add_edge("hypothesize", "investigate")

    inv_routes = {"investigate": "investigate", "synthesize": "synthesize"}
    if enable_critic:
        inv_routes["critic"] = "critic"
    workflow.add_conditional_edges("investigate", after_investigate, inv_routes)

    if enable_critic:
        workflow.add_conditional_edges(
            "critic",
            after_critic,
            {"investigate": "investigate", "synthesize": "synthesize"},
        )
    workflow.add_edge("synthesize", END)
    return workflow.compile()


def run_investigation(
    question: str,
    max_steps: int = 10,
    save_trace: bool = True,
    *,
    thread_id: str | None = None,
    enable_critic: bool = True,
    auto_clarify: bool = True,
    max_critic_rounds: int = 2,
    model: Any | None = None,
    api_key: str | None = None,
    traces_dir: Path = DEFAULT_TRACES_DIR,
    sessions_db_path: Path = DEFAULT_SESSIONS_DB,
) -> dict[str, Any]:
    """Run an end-to-end investigation and optionally save a JSON trace."""
    prior_context = (
        load_thread_context(thread_id, db_path=sessions_db_path) if thread_id else ""
    )
    graph = build_graph(
        model=model,
        enable_critic=enable_critic,
        auto_clarify=auto_clarify,
        api_key=api_key,
    )
    initial_state: InvestigationState = {
        "question": question,
        "thread_id": thread_id,
        "prior_context": prior_context,
        "assumptions": [],
        "clarifying_question": "",
        "needs_clarification": False,
        "hypotheses": [],
        "messages": [],
        "tool_log": [],
        "chart_paths": [],
        "step_count": 0,
        "max_steps": max_steps,
        "critic_verdict": {},
        "critic_rounds": 0,
        "max_critic_rounds": max_critic_rounds,
        "grounding_report": {},
        "final_memo": "",
    }
    final_state = graph.invoke(initial_state)

    needs_clarification = bool(final_state.get("needs_clarification", False))
    stopped_for_clarification = (not auto_clarify) and needs_clarification
    if thread_id and not stopped_for_clarification:
        save_turn(
            thread_id=thread_id,
            question=question,
            final_memo=final_state.get("final_memo", ""),
            tool_log=final_state.get("tool_log", []),
            db_path=sessions_db_path,
        )

    result: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "thread_id": thread_id,
        "title": make_trace_title(question),
        "question": question,
        "assumptions": final_state.get("assumptions", []),
        "needs_clarification": needs_clarification,
        "clarifying_question": final_state.get("clarifying_question", ""),
        "hypotheses": final_state.get("hypotheses", []),
        "tool_log": final_state.get("tool_log", []),
        "chart_paths": final_state.get("chart_paths", []),
        "step_count": final_state.get("step_count", 0),
        "max_steps": max_steps,
        "enable_critic": enable_critic,
        "auto_clarify": auto_clarify,
        "critic_rounds": final_state.get("critic_rounds", 0),
        "critic_verdict": final_state.get("critic_verdict", {}),
        "grounding_report": final_state.get("grounding_report", {}),
        "final_memo": final_state.get("final_memo", ""),
        "trace_path": None,
    }

    if save_trace:
        traces_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        trace_path = traces_dir / f"trace_{stamp}.json"
        result["trace_path"] = str(trace_path)
        trace_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    return result
