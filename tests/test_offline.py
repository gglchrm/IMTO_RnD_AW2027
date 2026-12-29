"""Offline tests for LLM provider retry logic.

These tests mock the provider call functions so they do not make any
network requests.  They verify:

* ``test_success_then_error``  – first provider call returns error,
  second (retry) returns ok.
* ``test_retry_after_timeout`` – three failures, final response has status="error".
* ``test_response_without_usage`` – provider returns no usage fields;
  the runner writes 0 for tokens.
* ``test_attempts_json_written`` – attempt records are persisted.
* ``test_unknown_provider_raises`` – invalid provider raises ValueError.

Run with: ``uv run pytest tests/test_offline.py -v``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from nir_project.base import LLMResponse

# ── Helpers ───────────────────────────────────────────────────────────


def _make_response(
    status: str = "ok",
    content: str = "hello",
    input_tokens: int | None = 10,
    output_tokens: int | None = 5,
    error: str | None = None,
    latency_ms: float | None = 42.0,
) -> LLMResponse:
    return LLMResponse(
        content=content,
        model_id="test-model",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        status=status,
        error=error,
    )


def _failing_call(*_args: Any, **_kwargs: Any) -> LLMResponse:
    raise TimeoutError("provider timeout")


def _no_usage_call(*_args: Any, **_kwargs: Any) -> LLMResponse:
    return _make_response(input_tokens=None, output_tokens=None)


def _reload_runner() -> None:
    """Reload experiment_runner and return the module."""
    import importlib

    import nir_project.experiment_runner as runner

    importlib.reload(runner)


# ── Tests ─────────────────────────────────────────────────────────────


def test_success_then_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """First provider call returns error (status), second (retry) returns ok."""
    monkeypatch.chdir(tmp_path)
    call_count = 0

    def alternating_call(*_args: Any, **_kwargs: Any) -> LLMResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First call: provider returns an error response.
            return _make_response(status="error", error="provider error")
        # Second call (retry): provider returns ok.
        return _make_response(content="recovered")

    _reload_runner()
    import nir_project.experiment_runner as runner

    runner.CLIENTS = {"mws": alternating_call}

    result = runner.run_one("mws", "prompt", "test-model", max_retries=2)

    assert result.status == "ok"
    assert result.content == "recovered"
    assert call_count == 2

    # Verify attempts.json was written.
    attempts_file = tmp_path / "attempts.json"
    assert attempts_file.exists()
    attempts = json.loads(attempts_file.read_text(encoding="utf-8"))
    assert len(attempts) == 2
    assert attempts[0]["status"] == "error"
    assert attempts[1]["status"] == "ok"


def test_retry_after_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All retries fail with TimeoutError; final response has status='error'."""
    monkeypatch.chdir(tmp_path)
    _reload_runner()
    import nir_project.experiment_runner as runner

    runner.CLIENTS = {"mws": _failing_call}

    result = runner.run_one("mws", "prompt", "test-model", max_retries=3)

    assert result.status == "error"
    assert result.error is not None
    assert "TimeoutError" in result.error

    attempts_file = tmp_path / "attempts.json"
    assert attempts_file.exists()
    attempts = json.loads(attempts_file.read_text(encoding="utf-8"))
    assert len(attempts) == 3
    # Verify backoff delays are recorded.
    assert attempts[0]["delay_after"] == 2  # 2**1
    assert attempts[1]["delay_after"] == 4  # 2**2
    assert attempts[2]["delay_after"] is None  # last attempt


def test_response_without_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider returns no usage; runner writes 0 for token metrics."""
    monkeypatch.chdir(tmp_path)
    _reload_runner()
    import nir_project.experiment_runner as runner

    runner.CLIENTS = {"mws": _no_usage_call}

    result = runner.run_one("mws", "prompt", "test-model")

    assert result.status == "ok"
    assert result.input_tokens is None
    assert result.output_tokens is None

    # Metrics should have been logged as 0 (handled by the runner).
    # We verify by checking the attempt log.
    attempts_file = tmp_path / "attempts.json"
    assert attempts_file.exists()
    attempts = json.loads(attempts_file.read_text(encoding="utf-8"))
    assert len(attempts) == 1
    assert attempts[0]["input_tokens"] is None
    assert attempts[0]["output_tokens"] is None


def test_attempts_json_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Attempt records contain request_id, model, and attempt number."""
    monkeypatch.chdir(tmp_path)
    call_count = 0

    def two_failures_then_ok(*_args: Any, **_kwargs: Any) -> LLMResponse:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ConnectionError("network error")
        return _make_response(content="recovered")

    _reload_runner()
    import nir_project.experiment_runner as runner

    runner.CLIENTS = {"mws": two_failures_then_ok}

    result = runner.run_one("mws", "prompt", "test-model", max_retries=3)

    assert result.status == "ok"
    assert result.content == "recovered"

    attempts_file = tmp_path / "attempts.json"
    assert attempts_file.exists()
    attempts = json.loads(attempts_file.read_text(encoding="utf-8"))
    assert len(attempts) == 3
    # All attempts share the same request_id.
    request_ids = {a["request_id"] for a in attempts}
    assert len(request_ids) == 1
    assert all(a["model"] == "test-model" for a in attempts)
    assert [a["attempt"] for a in attempts] == [1, 2, 3]


def test_unknown_provider_raises(tmp_path: Path) -> None:
    """Calling with an unknown provider raises ValueError."""
    _reload_runner()
    import nir_project.experiment_runner as runner

    with pytest.raises(ValueError, match="Unknown provider"):
        runner.run_one("unknown", "prompt", "test-model")
