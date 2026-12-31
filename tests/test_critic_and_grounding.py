"""Zero-API-token unit tests for the adversarial critic and number-grounding checker."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from analytics_agent.agent import run_investigation
from analytics_agent.agent.graph import ClarifyResult, CriticVerdict
from analytics_agent.agent.grounding import check_memo_grounding


def test_grounding_catches_fabricated_and_accepts_rounded_pct() -> None:
    tool_log = [
        {
            "step": 1,
            "tool": "run_sql",
            "args": {"query": "SELECT 1"},
            "output": {
                "ok": True,
                "rows": [[2837, 0.13675, 1510]],
            },
            "latency_ms": 1.2,
        }
    ]
    memo = (
        "## TL;DR\n"
        "In 2018-05-01 we observed 2,837 control users and 13.68% conversion "
        "with 1,510 tickets (p < 0.05, 95% CI). A fabricated stat was 99.42%.\n\n"
        "1. First recommendation.\n"
        "```sql\nSELECT 12345 FROM foo\n```"
    )
    report = check_memo_grounding(memo, tool_log)
    assert report["ok"] is False
    assert report["grounded_count"] == 3
    assert report["ungrounded_numbers"] == ["99.42%"]
    assert report["grounding_rate"] == 0.75


class CriticFakeModel:
    """Fake chat model with structured-output critic support."""

    def __init__(self, *, critic_fail_first: bool = True) -> None:
        self.critic_fail_first = critic_fail_first
        self.investigate_calls = 0
        self.critic_calls = 0

    def bind_tools(self, tools: list[Any]) -> CriticFakeModel:
        self.bound_tools = tools
        return self

    def with_structured_output(self, schema: type[Any]) -> Any:
        if schema is ClarifyResult:
            return _FakeClarifyRunnable()
        assert schema is CriticVerdict
        return _FakeCriticRunnable(self)

    def invoke(self, messages: list[Any]) -> AIMessage:
        system_text = str(messages[0].content) if messages else ""
        if "testable hypotheses" in system_text:
            return AIMessage(content="1. Check SRM.\n2. Check conversion by device.")
        if "executive memo" in system_text:
            return AIMessage(
                content=(
                    "## TL;DR\nSRM detected in 2,837 vs 3,163 users.\n\n"
                    "## Key Findings\nObserved split violates 50/50.\n\n"
                    "## Evidence & SQL\ncheck_srm called.\n\n"
                    "## Caveats\nMocked run.\n\n"
                    "## Recommended Next Steps\nFix assignment."
                )
            )

        self.investigate_calls += 1
        if self.investigate_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_srm",
                        "args": {"control_n": 2837, "treatment_n": 3163},
                        "id": "tc_1",
                        "type": "tool_call",
                    }
                ],
            )
        if self.investigate_calls == 3:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "two_proportion_ztest",
                        "args": {
                            "control_conv": 308,
                            "control_n": 2837,
                            "treatment_conv": 433,
                            "treatment_n": 3163,
                        },
                        "id": "tc_2",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Ready for review.")


class _FakeClarifyRunnable:
    def invoke(self, messages: list[Any]) -> ClarifyResult:
        return ClarifyResult(needs_clarification=False, assumptions=[])


class _FakeCriticRunnable:
    def __init__(self, parent: CriticFakeModel) -> None:
        self.parent = parent

    def invoke(self, messages: list[Any]) -> CriticVerdict:
        self.parent.critic_calls += 1
        if self.parent.critic_fail_first and self.parent.critic_calls == 1:
            return CriticVerdict(
                passed=False,
                issues=["Missing two_proportion_ztest check."],
                required_next_checks=["Run two_proportion_ztest on control vs treatment."],
            )
        return CriticVerdict(passed=True, issues=[], required_next_checks=[])


def test_critic_loops_back_then_passes() -> None:
    fake = CriticFakeModel(critic_fail_first=True)
    result = run_investigation(
        "Should we ship exp_checkout_srm?",
        max_steps=6,
        enable_critic=True,
        max_critic_rounds=2,
        save_trace=False,
        model=fake,
    )
    assert result["critic_rounds"] == 2
    assert fake.critic_calls == 2
    assert result["critic_verdict"]["passed"] is True
    assert result["step_count"] == 2
    assert [entry["tool"] for entry in result["tool_log"]] == [
        "check_srm",
        "two_proportion_ztest",
    ]
    assert result["grounding_report"]["ok"] is True


def test_enable_critic_false_skips_critic() -> None:
    fake = CriticFakeModel(critic_fail_first=True)
    result = run_investigation(
        "Should we ship exp_checkout_srm?",
        max_steps=6,
        enable_critic=False,
        save_trace=False,
        model=fake,
    )
    assert result["critic_rounds"] == 0
    assert fake.critic_calls == 0
    assert result["enable_critic"] is False
    assert "## TL;DR" in result["final_memo"]
    assert result["grounding_report"]["ok"] is True
    assert result["grounding_report"]["grounding_repaired"] is False


class _RepairFakeModel:
    """Fake model that emits a fabricated stat on synthesis to exercise 1-shot repair."""

    def __init__(self, repaired_memo: str) -> None:
        self.repaired_memo = repaired_memo
        self.investigate_calls = 0
        self.repair_calls = 0

    def bind_tools(self, tools: list[Any]) -> _RepairFakeModel:
        self.bound_tools = tools
        return self

    def with_structured_output(self, schema: type[Any]) -> Any:
        if schema is ClarifyResult:
            return _FakeClarifyRunnable()
        raise AssertionError(f"Unexpected schema: {schema}")

    def invoke(self, messages: list[Any]) -> AIMessage:
        system_text = str(messages[0].content) if messages else ""
        if "testable hypotheses" in system_text:
            return AIMessage(content="1. Check SRM.")
        if "grounding repair pass" in system_text:
            self.repair_calls += 1
            assert "99.42%" in str(messages[1].content)
            return AIMessage(content=self.repaired_memo)
        if "executive memo" in system_text:
            return AIMessage(
                content=(
                    "## Verdict\n"
                    "**Hold rollout.** SRM detected in 2,837 vs 3,163 users "
                    "with a fabricated lift of 99.42%.\n\n"
                    "## Next Steps\nFix assignment."
                )
            )
        self.investigate_calls += 1
        if self.investigate_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_srm",
                        "args": {"control_n": 2837, "treatment_n": 3163},
                        "id": "tc_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Done.")


def test_synthesize_grounding_self_repair_runs_once() -> None:
    clean_model = _RepairFakeModel(
        repaired_memo=(
            "## Verdict\n"
            "**Hold rollout.** SRM detected in 2,837 vs 3,163 users.\n\n"
            "## Next Steps\nFix assignment."
        )
    )
    repaired_result = run_investigation(
        "Should we ship exp_checkout_srm?",
        max_steps=4,
        enable_critic=False,
        save_trace=False,
        model=clean_model,
    )
    assert clean_model.repair_calls == 1
    assert repaired_result["grounding_report"]["grounding_repaired"] is True
    assert repaired_result["grounding_report"]["ok"] is True
    assert "99.42%" not in repaired_result["final_memo"]

    still_bad_model = _RepairFakeModel(
        repaired_memo=(
            "## Verdict\n"
            "**Hold rollout.** SRM detected in 2,837 vs 3,163 users (88.88% bad).\n\n"
            "## Next Steps\nFix assignment."
        )
    )
    capped_result = run_investigation(
        "Should we ship exp_checkout_srm?",
        max_steps=4,
        enable_critic=False,
        save_trace=False,
        model=still_bad_model,
    )
    assert still_bad_model.repair_calls == 1
    assert capped_result["grounding_report"]["ok"] is False
    assert capped_result["grounding_report"]["ungrounded_numbers"] == ["88.88%"]
