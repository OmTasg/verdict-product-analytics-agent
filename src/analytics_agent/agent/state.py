"""State schema for the LangGraph product analytics investigation agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class InvestigationState(TypedDict):
    """Shared state passed across hypothesize -> investigate -> synthesize nodes."""

    question: str
    hypotheses: list[str]
    messages: Annotated[list[BaseMessage], add_messages]
    tool_log: list[dict[str, Any]]
    chart_paths: list[str]
    step_count: int
    max_steps: int
    final_memo: str
