"""Application configuration loaded from environment variables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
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

    provider_mode: Literal["mock", "openai_compatible"] = "mock"
    llm_model: str = Field(default="mock-default", min_length=1)
    llm_base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    prompt_version: str = Field(default="v1", min_length=1)
    mock_latency_ms: float = Field(default=0.0, ge=0.0)

    database_path: Path = Path("data/eval_runs.sqlite3")
    default_dataset_path: Path = Path("data/datasets/sample_eval.jsonl")
    knowledge_base_dir: Path = Path("data/knowledge_base")
    rag_chunk_size: int = Field(default=400, gt=0)
    rag_chunk_overlap: int = Field(default=80, ge=0)
    rag_top_k: int = Field(default=3, gt=0)
    rag_relevance_threshold: float = Field(default=0.1, ge=0.0, le=1.0)

    def has_api_key(self) -> bool:
        """Return True only when a non-empty API key is configured."""
        return bool(self.llm_api_key and self.llm_api_key.get_secret_value().strip())

    def safe_summary(self) -> dict[str, str | float | bool]:
        """Return a log-safe configuration summary without exposing secrets."""
        return {
            "app_env": self.app_env,
            "log_level": self.log_level,
            "provider_mode": self.provider_mode,
            "llm_model": self.llm_model,
            "llm_base_url": self.llm_base_url,
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "prompt_version": self.prompt_version,
            "mock_latency_ms": self.mock_latency_ms,
            "api_key_configured": self.has_api_key(),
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
