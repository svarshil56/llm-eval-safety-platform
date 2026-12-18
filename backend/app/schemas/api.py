"""Pydantic request and response schemas for the FastAPI REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    """Consistent structured error envelope returned by all API exception handlers."""

    model_config = ConfigDict(extra="forbid")

    error: str
    detail: str
    status_code: int
    request_path: str | None = None


class HealthResponse(BaseModel):
    """Service readiness and non-secret runtime metadata."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    service: str = "AI Eval Studio API"
    version: str = "0.1.0"
    effective_provider_mode: str
    main_model: str
    judge_model: str
    openrouter_api_key_configured: bool
    openai_api_key_configured: bool
    database_path: str
    database_exists: bool
    schema_version: int | None = None
    timestamp: datetime


class SafeSettingsResponse(BaseModel):
    """Non-secret runtime settings exposed to the UI Settings page."""

    model_config = ConfigDict(extra="forbid")

    app_env: str
    log_level: str
    effective_provider_mode: str
    provider_mode: str
    llm_provider: str | None = None
    llm_mock_mode: bool | None = None
    main_model: str
    judge_model: str
    openrouter_base_url: str
    openrouter_model: str
    openrouter_judge_model: str
    openrouter_max_tokens: int | None = None
    openrouter_temperature: float
    openrouter_max_retries: int
    llm_timeout_seconds: float
    prompt_version: str
    mock_latency_ms: float
    openrouter_api_key_configured: bool
    api_key_configured: bool
    database_path: str
    database_exists: bool
    rag_top_k: int


class ModelCatalogItem(BaseModel):
    """Configured or selectable model entry with role & cost/key metadata."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    provider: Literal["mock", "openrouter", "openai_compatible"]
    role: Literal["main", "judge", "both"]
    description: str
    requires_api_key: bool
    available: bool
    is_mock: bool


class ModelsCatalogResponse(BaseModel):
    """Catalog of configured providers and models available to run evaluations."""

    model_config = ConfigDict(extra="forbid")

    effective_provider_mode: str
    models: list[ModelCatalogItem]


class ProviderTestRequest(BaseModel):
    """Request to verify connectivity for Mock, OpenRouter, or OpenAI-compatible provider."""

    model_config = ConfigDict(extra="forbid")

    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    role: Literal["main", "judge"] = "main"
    model_name: str | None = None
    prompt: str = Field(
        default="In one short sentence, what does HTTP status code 201 mean?",
        min_length=1,
        max_length=1000,
    )


class ProviderTestResponse(BaseModel):
    """Result of a single connectivity verification probe without mock fallback."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    provider: str
    model: str
    is_mock: bool
    latency_ms: float
    response_preview: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    error_message: str | None = None
