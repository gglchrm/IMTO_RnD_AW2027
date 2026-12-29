"""GigaChat provider client.

Environment variables (read lazily so ``load_dotenv()`` can run first):
    GIGACHAT_API_KEY  – API key for authentication
    GIGACHAT_VERIFY_SSL – "0" to disable certificate verification (default: True)

Note: ``gigachat`` is an optional dependency (``uv sync -E gigachat``).
Importing this module succeeds even when the SDK is not installed;
calls will raise ``ImportError`` at runtime instead.
"""

from __future__ import annotations

from os import getenv
from time import perf_counter, sleep
from typing import Any

from .base import LLMResponse

# Lazy helpers – read env only when a client is actually needed.
_ENV_TOKEN: str | None = None
_ENV_VERIFY: bool | None = None


def _token() -> str | None:
    global _ENV_TOKEN
    if _ENV_TOKEN is None:
        _ENV_TOKEN = getenv("GIGACHAT_API_KEY")
    return _ENV_TOKEN


def _verify_ssl() -> bool:
    global _ENV_VERIFY
    if _ENV_VERIFY is None:
        _ENV_VERIFY = getenv("GIGACHAT_VERIFY_SSL", "1") not in ("0", "false", "False")
    return _ENV_VERIFY


# Module-level slots filled on first call.
_GigaChat: Any = None
_Chat: Any = None
_Messages: Any = None
_MessagesRole: Any = None
_client: Any = None


def _ensure_imported() -> tuple[Any, Any, Any, Any]:
    """Import GigaChat SDK types on first call (optional dependency)."""
    global _GigaChat, _Chat, _Messages, _MessagesRole
    if _GigaChat is None:
        try:
            from gigachat import GigaChat
            from gigachat.models import Chat, Messages, MessagesRole
        except ImportError as exc:
            raise ImportError(
                "gigachat SDK is not installed. Install it with: uv sync -E gigachat"
            ) from exc
        _GigaChat = GigaChat
        _Chat = Chat
        _Messages = Messages
        _MessagesRole = MessagesRole
    return _GigaChat, _Chat, _Messages, _MessagesRole


def get_client() -> Any:
    """Return a GigaChat instance, importing the SDK on first call."""
    global _client
    if _client is None:
        gchat, *_ = _ensure_imported()
        _client = gchat(
            base_url="https://api.giga.chat/v1",
            credentials=_token(),
            scope="GIGACHAT_API_PERS",
            verify_ssl_certs=_verify_ssl(),
        )
    return _client


def call_model(
    prompt: str,
    model: str,
    max_retries: int = 3,
    temperature: float | None = None,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> LLMResponse:
    """Call GigaChat with retry and proper parameter passthrough.

    *temperature* and *max_tokens* are forwarded to the API via ``Chat``.
    """
    gchat, chat_cls, msg_cls, msg_role = _ensure_imported()

    last_error: str | None = None

    for attempt in range(1, max_retries + 1):
        t0 = perf_counter()
        try:
            chat = chat_cls(
                model=model,
                messages=[msg_cls(role=msg_role.USER, content=prompt)],
            )
            if temperature is not None:
                chat.temperature = temperature
            if max_tokens is not None:
                chat.max_tokens = max_tokens

            response = get_client().chat(chat)
            latency_ms = (perf_counter() - t0) * 1000

            usage = getattr(response, "usage", None)
            return LLMResponse(
                content=response.choices[0].message.content or "",
                model_id=model,
                input_tokens=getattr(usage, "input_tokens", None) if usage else None,
                output_tokens=getattr(usage, "output_tokens", None) if usage else None,
                latency_ms=latency_ms,
                status="ok",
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
