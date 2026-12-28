"""Zero-API-token unit tests for SQLite multi-turn session memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from analytics_agent.agent import run_investigation
from analytics_agent.agent.graph import ClarifyResult, CriticVerdict
from analytics_agent.agent.session_store import (
    list_threads,
    load_thread_context,
    save_turn,
)


def test_save_load_order_and_thread_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    save_turn(
        thread_id="t1",
        question="First question",
        final_memo="First memo finding.",
        tool_log=[{"tool": "run_sql", "args": {"query": "SELECT 1"}}],
        db_path=db_path,
    )
    save_turn(
        thread_id="t2",
        question="Other thread question",
        final_memo="Other thread memo.",
        tool_log=[],
        db_path=db_path,
    )
    save_turn(
        thread_id="t1",
        question="Second question",
        final_memo="Second memo finding.",
        tool_log=[{"tool": "run_sql", "args": {"query": "SELECT 2"}}],
        db_path=db_path,
    )

    ctx_t1 = load_thread_context("t1", max_turns=3, db_path=db_path)
    assert "First question" in ctx_t1
    assert "Second question" in ctx_t1
    assert "Other thread question" not in ctx_t1
    assert ctx_t1.index("First question") < ctx_t1.index("Second question")
    assert "SELECT 1" in ctx_t1
    assert "SELECT 2" in ctx_t1

    assert list_threads(db_path=db_path) == ["t1", "t2"]


def test_max_turns_trims_older_turns(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    for i in range(1, 5):
        save_turn(
            thread_id="t_trim",
            question=f"Q{i}",
            final_memo=f"Memo {i}",
            tool_log=[],
            db_path=db_path,
        )

    ctx = load_thread_context("t_trim", max_turns=2, db_path=db_path)
    assert "Q1" not in ctx
    assert "Q2" not in ctx
    assert "Q3" in ctx
    assert "Q4" in ctx
    assert ctx.index("Q3") < ctx.index("Q4")


def test_unknown_thread_returns_empty_string(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    assert load_thread_context("missing", db_path=db_path) == ""
    assert list_threads(db_path=db_path) == []


class _MemoryFakeModel:
    def __init__(self) -> None:
        self.seen_prompts: list[str] = []

    def bind_tools(self, tools: list[Any]) -> _MemoryFakeModel:
        return self

    def with_structured_output(self, schema: type[Any]) -> _StructuredStub:
        return _StructuredStub(schema)

    def invoke(self, messages: list[Any]) -> AIMessage:
        if messages:
            self.seen_prompts.append(" ".join(str(m.content) for m in messages))
        system_text = str(messages[0].content) if messages else ""
        if "testable hypotheses" in system_text:
            return AIMessage(content="1. Check trend.")
        if "executive memo" in system_text:
            return AIMessage(content="## TL;DR\nFound iOS 4.2.0 spike.")
        return AIMessage(content="Done investigating.")


class _StructuredStub:
    def __init__(self, schema: type[Any]) -> None:
        self.schema = schema

    def invoke(self, messages: list[Any]) -> Any:
        if self.schema is ClarifyResult:
            return ClarifyResult(needs_clarification=False, assumptions=[])
        assert self.schema is CriticVerdict
        return CriticVerdict(passed=True, issues=[], required_next_checks=[])


def test_run_investigation_passes_turn_1_context_to_turn_2(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    m1 = _MemoryFakeModel()
    r1 = run_investigation(
        "What caused the July 2018 checkout drop?",
        thread_id="t1",
        enable_critic=False,
        save_trace=False,
        model=m1,
        sessions_db_path=db_path,
    )
    assert r1["thread_id"] == "t1"
    assert "iOS 4.2.0" in r1["final_memo"]

    m2 = _MemoryFakeModel()
    run_investigation(
        "Now exclude that spike.",
        thread_id="t1",
        enable_critic=False,
        save_trace=False,
        model=m2,
        sessions_db_path=db_path,
    )
    assert any("What caused the July 2018 checkout drop?" in p for p in m2.seen_prompts)
    assert any("Found iOS 4.2.0 spike." in p for p in m2.seen_prompts)
