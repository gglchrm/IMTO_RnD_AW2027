"""Experiment runner: dispatches to provider clients and logs to MLflow.

Each model call is a separate MLflow run.  Retry attempts are recorded in
a JSON log (``attempts.json``) so that status, delay, and usage per attempt
are preserved even when the provider returns no usage data.

Environment variables read lazily by each provider module; call
``load_dotenv()`` in ``__main__`` or notebooks before importing this module.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow

from nir_project.gigachat_client import call_model as gigachat_call
from nir_project.mws_client import call_model as mws_call
from nir_project.yandex_client import call_model as yandex_call

from .base import LLMResponse

CLIENTS: dict[str, Any] = {
    "gigachat": gigachat_call,
    "yandex": yandex_call,
    "mws": mws_call,
}


@dataclass
class _AttemptLog:
    """One retry attempt, stored alongside the run."""

    request_id: str
    model: str
    attempt: int
    status: str
    latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    error: str | None
    delay_after: float | None  # sleep duration if retried


def _log_attempts(attempts: list[_AttemptLog], log_dir: Path) -> None:
    """Append attempt records to ``attempts.json`` in *log_dir*."""
    path = log_dir / "attempts.json"
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            existing = json.load(fh)
    existing.extend(asdict(a) for a in attempts)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(existing, fh, ensure_ascii=False, indent=2)


def run_one(
    provider: str,
    prompt: str,
    model: str,
    max_retries: int = 3,
    **kwargs: Any,
) -> LLMResponse:
    """Run one model call and log results to the *current* MLflow run.

    Creates a new MLflow run named after the model so that each provider
    call gets its own run and parameters are never re-logged.
    """
    if provider not in CLIENTS:
        raise ValueError(f"Unknown provider: {provider!r}. Known: {list(CLIENTS)}")

    call_fn = CLIENTS[provider]
    request_id = uuid.uuid4().hex[:8]
    attempts: list[_AttemptLog] = []

    with mlflow.start_run(run_name=model):
        mlflow.set_tags(
            {
                "provider": provider,
                "request_id": request_id,
                "model": model,
            }
        )

        last_error: str | None = None
        resp: LLMResponse | None = None

        for attempt in range(1, max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = call_fn(
                    prompt=prompt,
                    model=model,
                    max_retries=1,  # we manage retries here
                    **kwargs,
                )
                delay = (time.perf_counter() - t0) * 1000
                attempts.append(
                    _AttemptLog(
                        request_id=request_id,
                        model=model,
                        attempt=attempt,
                        status=resp.status,
                        latency_ms=resp.latency_ms,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        error=resp.error,
                        delay_after=None,
                    )
                )
                if resp.status == "ok":
                    break  # success – exit retry loop
            except Exception as exc:
                delay = (time.perf_counter() - t0) * 1000
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries:
                    backoff = 2**attempt
                    time.sleep(backoff)
                    attempts.append(
                        _AttemptLog(
                            request_id=request_id,
                            model=model,
                            attempt=attempt,
                            status="error",
                            latency_ms=delay,
                            input_tokens=None,
                            output_tokens=None,
                            error=last_error,
                            delay_after=backoff,
                        )
                    )
                else:
                    attempts.append(
                        _AttemptLog(
                            request_id=request_id,
                            model=model,
                            attempt=attempt,
                            status="error",
                            latency_ms=delay,
                            input_tokens=None,
                            output_tokens=None,
                            error=last_error,
                            delay_after=None,
                        )
                    )

        if resp is None:
            resp = LLMResponse(
                content="",
                model_id=model,
                status="error",
                error=last_error,
            )

        # Log final metrics – use None → 0 only for missing usage fields.
        mlflow.log_metrics(
            {
                "latency_ms": resp.latency_ms or 0.0,
                "input_tokens": resp.input_tokens or 0,
                "output_tokens": resp.output_tokens or 0,
            }
        )

        # Log parameters – each run_one creates its own MLflow run,
        # so parameters are never re-logged within the same run.
        mlflow.log_params({"status": resp.status, "model": model})

        if resp.error:
            # Log error presence as a metric; full text is in the attempt log.
            mlflow.log_metric("error_code", 1)

        # Persist attempt details.
        _log_attempts(attempts, Path("."))

        return resp
