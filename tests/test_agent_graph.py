"""Zero-API-token unit tests for the LangGraph investigation workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from analytics_agent.agent import build_graph, run_investigation


class FakeChatModel:
    """Minimal fake chat model matching LangChain's bind_tools/invoke interface."""

    def __init__(self, *, loop_forever: bool = False) -> None:
        self.loop_forever = loop_forever
        self.investigate_calls = 0

    def bind_tools(self, tools: list[Any]) -> FakeChatModel:
        self.bound_tools = tools
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        system_text = str(messages[0].content) if messages else ""
        if "testable hypotheses" in system_text:
            return AIMessage(
                content=(
                    "1. Check for sample ratio mismatch.\n"
                    "2. Check conversion rate difference."
                )
            )
        if "executive memo" in system_text:
            return AIMessage(
                content=(
                    "## TL;DR\nSRM check completed.\n\n"
                    "## Key Findings\nObserved mock evidence.\n\n"
                    "## Evidence & SQL\nRecorded in tool_log.\n\n"
                    "## Caveats\nMocked test run.\n\n"
                    "## Recommended Next Steps\nInvestigate randomization."
                )
            )

        self.investigate_calls += 1
        if self.loop_forever or self.investigate_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_srm",
                        "args": {"control_n": 2837, "treatment_n": 3163},
                        "id": f"tc_{self.investigate_calls}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Finished gathering tool evidence.")


def test_graph_compiles_cleanly() -> None:
    graph = build_graph(model=FakeChatModel())
    assert graph is not None
    assert "hypothesize" in graph.nodes
    assert "investigate" in graph.nodes
    assert "synthesize" in graph.nodes


def test_single_tool_call_routing_and_trace(tmp_path: Path) -> None:
    fake = FakeChatModel(loop_forever=False)
    result = run_investigation(
        "Should we ship exp_checkout_srm?",
        max_steps=5,
        save_trace=True,
        model=fake,
        traces_dir=tmp_path,
    )

    assert len(result["hypotheses"]) == 2
    assert result["step_count"] == 1
    assert len(result["tool_log"]) == 1
    assert result["tool_log"][0]["tool"] == "check_srm"
    assert result["tool_log"][0]["output"]["srm_detected"] is True
    assert result["tool_log"][0]["latency_ms"] >= 0.0
    assert "## TL;DR" in result["final_memo"]
    assert result["trace_path"] is not None
    assert Path(result["trace_path"]).exists()


def test_max_steps_stops_infinite_tool_loop() -> None:
    fake = FakeChatModel(loop_forever=True)
    result = run_investigation(
        "Loop forever test",
        max_steps=2,
        save_trace=False,
        model=fake,
    )

    assert result["step_count"] == 2
    assert len(result["tool_log"]) == 2
    assert fake.investigate_calls == 2
    assert "## TL;DR" in result["final_memo"]
    assert result["trace_path"] is None
