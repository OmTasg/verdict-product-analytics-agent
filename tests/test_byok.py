"""Zero-secret unit tests for Bring Your Own Key (BYOK) support."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import app.server as server
from analytics_agent.agent.graph import ClarifyResult, CriticVerdict, run_investigation
from analytics_agent.llm import get_chat_model

FAKE_BYOK = "AIza-TEST-SECRET-BYOK-9999"


class _FakeModel:
    def bind_tools(self, _tools: list[Any]) -> _FakeModel:
        return self

    def with_structured_output(self, schema: type[Any]) -> Any:
        runner = MagicMock()
        if schema is ClarifyResult:
            runner.invoke.return_value = ClarifyResult(needs_clarification=False, assumptions=[])
        elif schema is CriticVerdict:
            runner.invoke.return_value = CriticVerdict(
                passed=True, issues=[], required_next_checks=[]
            )
        return runner

    def invoke(self, _messages: list[Any]) -> AIMessage:
        return AIMessage(content="Summary complete.")


def test_get_chat_model_uses_explicit_api_key_without_mutating_env(monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with patch("analytics_agent.llm.ChatGoogleGenerativeAI") as mock_cls:
        get_chat_model(api_key=f"  {FAKE_BYOK}  ")
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["google_api_key"] == FAKE_BYOK
    assert os.getenv("GEMINI_API_KEY") is None
    assert os.getenv("GOOGLE_API_KEY") is None


def test_api_key_never_written_to_trace_json(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    db_path = tmp_path / "sessions.db"
    result = run_investigation(
        "Quick test question?",
        save_trace=True,
        thread_id="byok_test_thread",
        api_key=FAKE_BYOK,
        model=_FakeModel(),
        traces_dir=traces_dir,
        sessions_db_path=db_path,
    )
    assert "api_key" not in result
    assert FAKE_BYOK not in json.dumps(result)
    saved_files = list(traces_dir.glob("trace_*.json"))
    assert len(saved_files) == 1
    assert FAKE_BYOK not in saved_files[0].read_text(encoding="utf-8")


def test_api_config_and_401_when_server_key_disabled(monkeypatch: Any) -> None:
    monkeypatch.setattr(server, "ALLOW_SERVER_KEY", False)
    monkeypatch.setenv("GEMINI_API_KEY", "server-secret-should-not-be-used")
    client = TestClient(server.app)

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    assert cfg.json()["allow_server_key"] is False
    assert cfg.json()["has_server_key"] is False

    res = client.post("/api/investigate", json={"question": "test"})
    assert res.status_code == 401
    assert "API Key & Safety Guide" in res.json()["detail"]

    res_stream = client.post("/api/investigate/stream", json={"question": "test"})
    assert res_stream.status_code == 401
    assert "API Key & Safety Guide" in res_stream.json()["detail"]
