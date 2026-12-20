"""LangGraph v0.1 Product Analytics Agent (hypothesize -> investigate -> synthesize)."""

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
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_hypotheses(text: str) -> list[str]:
    """Parse 2-4 concise bullet/numbered hypotheses from model output."""
    lines: list[str] = []
    for raw in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", raw).strip()
        if cleaned:
            lines.append(cleaned)
    return lines[:4] if lines else ([text.strip()] if text.strip() else [])


def _compact_output(output: Any, max_chars: int = 2000) -> Any:
    """Keep tool outputs compact in tool_log while preserving structured data."""
    try:
        serialized = json.dumps(output, default=str)
    except TypeError:
        serialized = str(output)
    if len(serialized) <= max_chars:
        return output
    return {"truncated_preview": serialized[:max_chars] + "..."}


def build_graph(model: Any | None = None) -> CompiledStateGraph:
    """Compile the 3-node LangGraph investigation workflow.

    Accepts an optional injected chat model (for zero-API-token unit tests).
    """
    chat_model = model if model is not None else get_chat_model()
    bound_model = chat_model.bind_tools(TOOLS)

    def hypothesize_node(state: InvestigationState) -> dict[str, Any]:
        schema_summary = get_schema()
        guidance = _load_metrics_guidance()
        prompt = [
            SystemMessage(
                content=(
                    "You are a senior product analytics investigator. "
                    "Given the database schema, guidance, and user question, list 2 to 4 concise, "
                    "testable hypotheses—one per line, no preamble."
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {state['question']}\n\n"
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
            guidance = _load_metrics_guidance()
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
                        "4. Filter bot traffic (device_type='web_other' AND "
                        "traffic_source='promo_scraper') when analyzing app_events.\n"
                        "5. Use only verified numbers from tool outputs; stop calling tools "
                        "once you have enough evidence.\n\n"
                        f"Guidance:\n{guidance}"
                    )
                ),
                HumanMessage(
                    content=(
                        f"Question: {state['question']}\n\n"
                        f"Hypotheses to test:\n{hyp_text}\n\n"
                        f"Available Schema:\n{schema_summary}\n\n"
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

                tool_log.append(
                    {
                        "step": step_count,
                        "tool": tool_name,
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

    def should_continue(state: InvestigationState) -> str:
        messages = state.get("messages") or []
        last_msg = messages[-1] if messages else None
        made_tool_call = isinstance(last_msg, ToolMessage)
        if made_tool_call and state.get("step_count", 0) < state.get("max_steps", 10):
            return "investigate"
        return "synthesize"

    def synthesize_node(state: InvestigationState) -> dict[str, Any]:
        evidence_json = json.dumps(state.get("tool_log") or [], indent=2, default=str)
        hyp_text = "\n".join(f"- {h}" for h in state.get("hypotheses", []))
        charts_text = "\n".join(f"- {p}" for p in state.get("chart_paths", [])) or "None"
        prompt = [
            SystemMessage(
                content=(
                    "You are a senior product analytics lead writing an executive memo.\n"
                    "STRICT GROUNDING RULE: Cite ONLY numbers, SQL, and facts that appear "
                    "verbatim in the tool_log evidence below. Do NOT invent numbers.\n"
                    "Structure your Markdown memo with these exact sections:\n"
                    "## TL;DR\n"
                    "## Key Findings\n"
                    "## Evidence & SQL\n"
                    "## Caveats\n"
                    "## Recommended Next Steps"
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {state['question']}\n\n"
                    f"Hypotheses:\n{hyp_text}\n\n"
                    f"Charts Generated:\n{charts_text}\n\n"
                    f"Tool Log Evidence (source of truth):\n{evidence_json}"
                )
            ),
        ]
        response = invoke_with_retry(lambda: chat_model.invoke(prompt))
        return {"final_memo": _message_text(response)}

    workflow = StateGraph(InvestigationState)
    workflow.add_node("hypothesize", hypothesize_node)
    workflow.add_node("investigate", investigate_node)
    workflow.add_node("synthesize", synthesize_node)

    workflow.add_edge(START, "hypothesize")
    workflow.add_edge("hypothesize", "investigate")
    workflow.add_conditional_edges(
        "investigate",
        should_continue,
        {"investigate": "investigate", "synthesize": "synthesize"},
    )
    workflow.add_edge("synthesize", END)
    return workflow.compile()


def run_investigation(
    question: str,
    max_steps: int = 10,
    save_trace: bool = True,
    *,
    model: Any | None = None,
    traces_dir: Path = DEFAULT_TRACES_DIR,
) -> dict[str, Any]:
    """Run an end-to-end investigation and optionally save a JSON trace."""
    graph = build_graph(model=model)
    initial_state: InvestigationState = {
        "question": question,
        "hypotheses": [],
        "messages": [],
        "tool_log": [],
        "chart_paths": [],
        "step_count": 0,
        "max_steps": max_steps,
        "final_memo": "",
    }
    final_state = graph.invoke(initial_state)

    result: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "question": question,
        "hypotheses": final_state.get("hypotheses", []),
        "tool_log": final_state.get("tool_log", []),
        "chart_paths": final_state.get("chart_paths", []),
        "step_count": final_state.get("step_count", 0),
        "max_steps": max_steps,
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
