"""Yandex Cloud AI provider client.

Environment variables (read lazily so ``load_dotenv()`` can run first):
    YANDEX_API_KEY   – IAM token for authentication
    YANDEX_FOLDER_ID – folder ID used to build the model URI
"""

from __future__ import annotations

from os import getenv
from time import perf_counter, sleep
from typing import Any

from openai import OpenAI

from .base import LLMResponse

BASE_URL = "https://ai.api.cloud.yandex.net/v1"

# Lazy helpers
_API_KEY: str | None = None
_FOLDER_ID: str | None = None
_client: OpenAI | None = None


def _api_key() -> str | None:
    global _API_KEY
    if _API_KEY is None:
        _API_KEY = getenv("YANDEX_API_KEY")
    return _API_KEY


def _folder_id() -> str | None:
    global _FOLDER_ID
    if _FOLDER_ID is None:
        _FOLDER_ID = getenv("YANDEX_FOLDER_ID")
    return _FOLDER_ID


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=_api_key(),
            base_url=BASE_URL,
            project=_folder_id(),  # folder_id goes here for Yandex
            timeout=60.0,
            max_retries=0,
        )
    return _client


def _model_uri(model: str) -> str:
    """Yandex expects ``gpt://<folder_id>/<model>``."""
    if model.startswith("gpt://"):
        return model
    return f"gpt://{_folder_id()}/{model}"


def call_model(
    prompt: str,
    model: str,
    max_retries: int = 3,
    **kwargs: Any,
) -> LLMResponse:
    last_error: str | None = None
    model_uri = _model_uri(model)

    for attempt in range(1, max_retries + 1):
        t0 = perf_counter()
        try:
            response = get_client().chat.completions.create(
                model=model_uri,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            latency_ms = (perf_counter() - t0) * 1000
            usage = response.usage
            return LLMResponse(
                content=response.choices[0].message.content or "",
                model_id=model,
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
                latency_ms=latency_ms,
                status="ok",
                raw=response.model_dump(),
            )
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt < max_retries:
                sleep(2**attempt)

    return LLMResponse(
        content="",
        model_id=model,
        status="error",
        error=last_error,
    )


def generate(prompt: str, model: str) -> str:
    return call_model(prompt, model).content
