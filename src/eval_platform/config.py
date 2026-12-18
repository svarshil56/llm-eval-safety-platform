"""Application configuration loaded from environment variables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration with safe defaults for mock-mode execution."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock"
    llm_provider: Literal["mock", "openai_compatible", "openrouter"] | None = None
    llm_mock_mode: bool | None = None
    llm_model: str = Field(default="mock-default", min_length=1)
    llm_base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    prompt_version: str = Field(default="v1", min_length=1)
    mock_latency_ms: float = Field(default=0.0, ge=0.0)

    # OpenRouter real LLM configuration (free models by default)
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", min_length=1
    )
    openrouter_model: str = Field(
        default="nvidia/nemotron-3-ultra-550b-a55b:free", min_length=1
    )
    openrouter_judge_model: str = Field(
        default="z-ai/glm-5.3:free", min_length=1
    )
    openrouter_max_tokens: int | None = Field(default=None, gt=0)
    openrouter_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @field_validator("openrouter_max_tokens", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        """Convert blank environment values (e.g. OPENROUTER_MAX_TOKENS='') to None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value
    openrouter_max_retries: int = Field(default=2, ge=0, le=5)
    openrouter_app_title: str = Field(
        default="LLM Evaluation & Safety Platform", min_length=1
    )
    openrouter_site_url: str | None = None

    database_path: Path = Path("data/eval_runs.sqlite3")
    default_dataset_path: Path = Path("data/datasets/sample_eval.jsonl")
    knowledge_base_dir: Path = Path("data/knowledge_base")
    rag_chunk_size: int = Field(default=400, gt=0)
    rag_chunk_overlap: int = Field(default=80, ge=0)
    rag_top_k: int = Field(default=3, gt=0)
    rag_relevance_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    rag_retriever: Literal["tfidf", "embedding"] = "tfidf"
    rag_embedding_model: str = Field(default="all-MiniLM-L6-v2", min_length=1)

    def resolve_provider_mode(
        self,
    ) -> Literal["mock", "openai_compatible", "openrouter"]:
        """Resolve effective provider mode from LLM_MOCK_MODE, LLM_PROVIDER, and PROVIDER_MODE."""
        if self.llm_mock_mode is True:
            return "mock"
        if self.llm_provider is not None:
            return self.llm_provider
        if self.llm_mock_mode is False and self.provider_mode == "mock":
            return "openrouter"
        return self.provider_mode

    def resolve_main_model(self) -> str:
        """Return the configured model ID for main generation/QA/RAG."""
        if self.resolve_provider_mode() == "openrouter":
            return self.openrouter_model
        return self.llm_model

    def resolve_judge_model(self) -> str:
        """Return the configured model ID for independent LLM-as-a-Judge scoring."""
        if self.resolve_provider_mode() == "openrouter":
            return self.openrouter_judge_model
        return self.llm_model

    def has_api_key(self) -> bool:
        """Return True only when a non-empty LLM_API_KEY is configured."""
        return bool(self.llm_api_key and self.llm_api_key.get_secret_value().strip())

    def has_openrouter_api_key(self) -> bool:
        """Return True only when a non-empty OPENROUTER_API_KEY is configured."""
        return bool(
            self.openrouter_api_key
            and self.openrouter_api_key.get_secret_value().strip()
        )

    def has_active_api_key(self) -> bool:
        """Return True if the effective provider mode does not need or has a key configured."""
        mode = self.resolve_provider_mode()
        if mode == "mock":
            return True
        if mode == "openrouter":
            return self.has_openrouter_api_key()
        return self.has_api_key()

    def safe_summary(self) -> dict[str, str | float | bool | None]:
        """Return a log-safe configuration summary without exposing secrets."""
        return {
            "app_env": self.app_env,
            "log_level": self.log_level,
            "provider_mode": self.provider_mode,
            "effective_provider_mode": self.resolve_provider_mode(),
            "llm_provider": self.llm_provider,
            "llm_mock_mode": self.llm_mock_mode,
            "llm_model": self.llm_model,
            "llm_base_url": self.llm_base_url,
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "prompt_version": self.prompt_version,
            "mock_latency_ms": self.mock_latency_ms,
            "api_key_configured": self.has_api_key(),
            "openrouter_base_url": self.openrouter_base_url,
            "openrouter_model": self.openrouter_model,
            "openrouter_judge_model": self.openrouter_judge_model,
            "openrouter_api_key_configured": self.has_openrouter_api_key(),
            "openrouter_max_retries": self.openrouter_max_retries,
            "database_path": str(self.database_path),
            "default_dataset_path": str(self.default_dataset_path),
            "knowledge_base_dir": str(self.knowledge_base_dir),
            "rag_chunk_size": self.rag_chunk_size,
            "rag_chunk_overlap": self.rag_chunk_overlap,
            "rag_top_k": self.rag_top_k,
            "rag_relevance_threshold": self.rag_relevance_threshold,
        }


def get_settings() -> Settings:
    """Create a Settings instance from the current environment and optional .env file."""
    return Settings()


if __name__ == "__main__":
    print(json.dumps(get_settings().safe_summary(), indent=2))
