"""Settings for LLM providers and experiment configuration.

Provides ``get_models(provider)`` and ``get_settings()``.  Environment
variables are read lazily so that ``load_dotenv()`` in ``__main__`` or
notebooks can populate them before any client is created.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Provider model lists ──────────────────────────────────────────────

PROVIDER_MODELS: dict[str, list[str]] = {
    "gigachat": ["GigaChat", "GigaChat-Pro"],
    "mws": ["glm", "kimi", "qwen-mws"],
    "yandex": ["YandexGPT Lite", "YandexGPT Pro"],
}


def get_models(provider: str) -> list[str]:
    """Return the list of model aliases for *provider*."""
    if provider not in PROVIDER_MODELS:
        raise ValueError(f"Unknown provider: {provider!r}. Known: {list(PROVIDER_MODELS)}")
    return list(PROVIDER_MODELS[provider])


# ── Experiment settings (from .env / environment) ─────────────────────


class Settings(BaseSettings):
    """Values from ``.env`` or the environment, validated once at start."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "nir-project"
    seed: int = 42
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")


def get_settings() -> Settings:
    """Read the settings once; pass the object around instead of reading os.environ."""
    return Settings()
