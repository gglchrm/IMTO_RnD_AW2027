"""Shared types for LLM clients and the experiment runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResponse:
    """Result of a single LLM call."""

    content: str
    model_id: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    status: str = "ok"  # ok | error | empty | unavailable
    error: str | None = None
    raw: dict[str, Any] | None = None


class LLMClient(Protocol):
    """Contract for an LLM provider client.

    Any module exposing ``call_model(prompt, model, **kwargs) -> LLMResponse``
    can be plugged into the experiment runner.
    """

    def call_model(
        self,
        prompt: str,
        model: str,
        max_retries: int = ...,
        **kwargs: Any,
    ) -> LLMResponse: ...
