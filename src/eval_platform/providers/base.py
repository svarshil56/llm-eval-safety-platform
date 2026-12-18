"""Common LLM provider protocol, request/response schemas, exceptions, and safe logging."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger("eval_platform.providers")


class ProviderError(RuntimeError):
    """Base exception for provider configuration, transport, and response failures."""


class ProviderConfigError(ProviderError):
    """Raised when required provider settings or credentials are missing or invalid."""


class ProviderTimeoutError(ProviderError):
    """Raised when an upstream LLM request exceeds the configured timeout."""


class ProviderHTTPError(ProviderError):
    """Raised when an upstream LLM API returns an HTTP 4xx/5xx error."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class ProviderResponseError(ProviderError):
    """Raised when an upstream LLM response is malformed or missing required fields."""


class Message(BaseModel):
    """Normalized chat message passed to an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None


class ToolCall(BaseModel):
    """Structured tool invocation requested by a model."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "name")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned


class TokenUsage(BaseModel):
    """Token counts reported or estimated for a provider call."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class LLMResponse(BaseModel):
    """Normalized response returned by every LLMProvider implementation."""

    model_config = ConfigDict(extra="forbid")

    content: str
    provider: str
    model: str
    prompt_version: str = "v1"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latency_ms: float = Field(ge=0.0)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage | None = None
    generation_id: str | None = None
    cost_usd: float | None = Field(default=None, ge=0.0)
    sequence_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    is_mock: bool = False
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("provider", "model", "prompt_version", "finish_reason")
    @classmethod
    def _require_non_empty_meta(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by all mock and real LLM providers."""

    provider_name: str
    default_model: str

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Generate a normalized LLMResponse from chat messages."""
        ...


def log_provider_call(
    *,
    provider: str,
    model: str,
    prompt_version: str,
    timestamp: datetime,
    latency_ms: float,
    status: str,
) -> None:
    """Emit metadata-only logs for a provider call without prompts or credentials."""
    logger.info(
        "provider=%s model=%s prompt_version=%s timestamp=%s latency_ms=%.2f status=%s",
        provider,
        model,
        prompt_version,
        timestamp.isoformat(),
        latency_ms,
        status,
    )
