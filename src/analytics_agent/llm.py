"""LLM factory and transient rate-limit retry helper."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import TypeVar

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

T = TypeVar("T")

TRANSIENT_ERROR_MARKERS: tuple[str, ...] = (
    "429",
    "rate limit",
    "resource exhausted",
    "resourceexhausted",
    "quota",
    "temporarily unavailable",
    "503",
)


def get_chat_model(
    model_name: str | None = None,
    temperature: float | None = None,
    api_key: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Instantiate a Gemini chat model using an explicit key or environment variables."""
    resolved_key = (api_key.strip() if api_key else "") or (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    )
    resolved_model = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    kwargs: dict[str, object] = {
        "model": resolved_model,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if resolved_key:
        kwargs["google_api_key"] = resolved_key
    return ChatGoogleGenerativeAI(**kwargs)


def invoke_with_retry(
    fn: Callable[[], T],
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> T:
    """Invoke a callable with exponential backoff on transient 429/rate-limit errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - retry only known transient errors
            message = str(exc).lower()
            is_transient = any(marker in message for marker in TRANSIENT_ERROR_MARKERS)
            if not is_transient or attempt >= max_retries - 1:
                raise
            last_exc = exc
            time.sleep(base_delay * (2**attempt))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("invoke_with_retry exited unexpectedly.")
