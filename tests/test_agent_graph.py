"""Zero-API-token unit tests for the LangGraph investigation workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from analytics_agent.agent import build_graph, run_investigation
from analytics_agent.agent.graph import (
    ClarifyResult,
    CriticVerdict,
    _load_compact_metrics_table,
)


class _FakeClarify:
    def __init__(
        self,
        *,
        needs_clarification: bool = False,
        clarifying_question: str = "",
        assumptions: list[str] | None = None,
    ) -> None:
        self.needs_clarification = needs_clarification
        self.clarifying_question = clarifying_question
        self.assumptions = assumptions or []

    def invoke(self, messages: list[Any]) -> ClarifyResult:
        return ClarifyResult(
            needs_clarification=self.needs_clarification,
            clarifying_question=self.clarifying_question,
            assumptions=self.assumptions,
        )


class _PassCritic:
    def __init__(self, parent: FakeChatModel | None = None, *, fail_first: bool = False) -> None:
        self.parent = parent
        self.fail_first = fail_first

    def invoke(self, messages: list[Any]) -> CriticVerdict:
        if self.parent is not None:
            self.parent.critic_calls += 1
            if self.fail_first and self.parent.critic_calls == 1:
                return CriticVerdict(
                    passed=False,
                    issues=["Missing two_proportion_ztest check."],
                    required_next_checks=["Run two_proportion_ztest on control vs treatment."],
                )
        return CriticVerdict(passed=True, issues=[], required_next_checks=[])


class FakeChatModel:
    """Minimal fake chat model matching LangChain's bind_tools/invoke interface."""

    def __init__(
        self,
        *,
        loop_forever: bool = False,
        critic_fail_first: bool = False,
        needs_clarification: bool = False,
        clarifying_question: str = "",
        assumptions: list[str] | None = None,
    ) -> None:
        self.loop_forever = loop_forever
        self.critic_fail_first = critic_fail_first
        self.needs_clarification = needs_clarification
        self.clarifying_question = clarifying_question
        self.assumptions = assumptions or []
        self.investigate_calls = 0
        self.critic_calls = 0

    def bind_tools(self, tools: list[Any]) -> FakeChatModel:
        self.bound_tools = tools
        return self

    def with_structured_output(self, schema: type[Any]) -> Any:
        if schema is ClarifyResult:
            return _FakeClarify(
                needs_clarification=self.needs_clarification,
                clarifying_question=self.clarifying_question,
                assumptions=self.assumptions,
            )
        assert schema is CriticVerdict
        return _PassCritic(self, fail_first=self.critic_fail_first)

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


def test_critic_fails_once_then_passes() -> None:
    fake = FakeChatModel(critic_fail_first=True)
    result = run_investigation(
        "Should we ship exp_checkout_srm?",
        max_steps=5,
        enable_critic=True,
        max_critic_rounds=2,
        save_trace=False,
        model=fake,
    )

    assert result["critic_rounds"] == 2
    assert fake.critic_calls == 2
    assert result["critic_verdict"]["passed"] is True
    assert "## TL;DR" in result["final_memo"]


def test_enable_critic_false_skips_critic() -> None:
    fake = FakeChatModel(critic_fail_first=True)
    result = run_investigation(
        "Should we ship exp_checkout_srm?",
        max_steps=5,
        enable_critic=False,
        save_trace=False,
        model=fake,
    )

    assert result["critic_rounds"] == 0
    assert fake.critic_calls == 0
    assert result["enable_critic"] is False
    assert "## TL;DR" in result["final_memo"]


def test_auto_clarify_false_returns_question_without_sql() -> None:
    fake = FakeChatModel(
        needs_clarification=True,
        clarifying_question="Do you mean review score drop or shipping delays?",
        assumptions=["Interpreting 'unhappy' could mean reviews or refunds."],
    )
    result = run_investigation(
        "Why are customers unhappy lately?",
        auto_clarify=False,
        save_trace=False,
        model=fake,
    )

    assert result["needs_clarification"] is True
    assert "review score drop" in result["clarifying_question"]
    assert result["tool_log"] == []
    assert result["step_count"] == 0
    assert fake.investigate_calls == 0


def test_auto_clarify_true_proceeds_with_assumptions() -> None:
    fake = FakeChatModel(
        needs_clarification=True,
        clarifying_question="Should this include freight?",
        assumptions=["Using order_total (item_total + freight_total) for AOV."],
    )
    result = run_investigation(
        "What is our average order value?",
        auto_clarify=True,
        save_trace=False,
        model=fake,
    )

    assert result["needs_clarification"] is True
    assert result["assumptions"] == ["Using order_total (item_total + freight_total) for AOV."]
    assert result["step_count"] == 1
    assert "## TL;DR" in result["final_memo"]


def test_compact_metrics_table_includes_refund_rate_filter() -> None:
    table = _load_compact_metrics_table()
    assert "refund_rate" in table
    assert "FILTER (WHERE converted)" in table
    assert "customer_unique_id" in table
    assert len(table.splitlines()) == 10  # header + separator + 8 metrics
