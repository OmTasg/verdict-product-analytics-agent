"""State schema for the LangGraph product analytics investigation agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class InvestigationState(TypedDict):
    """Shared state passed across clarify -> hypothesize -> investigate -> critic -> synthesize."""

    question: str
    thread_id: str | None
    prior_context: str
    assumptions: list[str]
    clarifying_question: str
    needs_clarification: bool
    hypotheses: list[str]
    messages: Annotated[list[BaseMessage], add_messages]
    tool_log: list[dict[str, Any]]
    chart_paths: list[str]
    step_count: int
    max_steps: int
    critic_verdict: dict[str, Any]
    critic_rounds: int
    max_critic_rounds: int
    grounding_report: dict[str, Any]
    final_memo: str
