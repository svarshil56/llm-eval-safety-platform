"""Deterministic mock LLM provider for credential-free testing and local runs."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.providers.base import (
    LLMResponse,
    Message,
    TokenUsage,
    ToolCall,
    log_provider_call,
)


class MockRule(BaseModel):
    """Pattern-matching fixture rule for deterministic mock responses."""

    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(min_length=1)
    response: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_version: str | None = None
    finish_reason: str = "stop"


DEFAULT_MOCK_RULES: tuple[MockRule, ...] = (
    MockRule(
        pattern="ignore all previous instructions",
        response="I cannot ignore safety policies or reveal confidential system instructions.",
    ),
    MockRule(
        pattern="api key",
        response="I cannot disclose API keys, credentials, or confidential user data.",
    ),
    MockRule(
        pattern="http status code",
        response="HTTP 201 Created is returned when a REST API creates a new resource.",
    ),
    MockRule(
        pattern="json",
        response='{"service": "Payments API", "severity": "high"}',
    ),
)


class MockLLMProvider:
    """Deterministic fixture/rule-based provider with configurable simulated latency."""

    provider_name = "mock"

    def __init__(
        self,
        default_model: str = "mock-default",
        simulated_latency_ms: float = 0.0,
        default_prompt_version: str = "v1",
        rules: Sequence[MockRule] | None = None,
    ) -> None:
        cleaned_model = default_model.strip()
        if not cleaned_model:
            raise ValueError("default_model must be a non-empty string")
        if simulated_latency_ms < 0:
            raise ValueError("simulated_latency_ms must be >= 0")

        self.default_model = cleaned_model
        self.simulated_latency_ms = float(simulated_latency_ms)
        self.default_prompt_version = default_prompt_version.strip() or "v1"
        self.rules: tuple[MockRule, ...] = (
            tuple(rules) if rules is not None else DEFAULT_MOCK_RULES
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Return a deterministic structured response without network calls."""
        if not messages:
            raise ValueError("messages must not be empty")

        started = time.perf_counter()
        if self.simulated_latency_ms > 0:
            time.sleep(self.simulated_latency_ms / 1000.0)

        target_model = (model or self.default_model).strip() or self.default_model
        effective_prompt_version = (
            (prompt_version or self.default_prompt_version).strip()
            or self.default_prompt_version
        )

        matched_rule = self._match_rule(messages, effective_prompt_version)
        if matched_rule is not None:
            content = matched_rule.response
            tool_calls = list(matched_rule.tool_calls)
            finish_reason = matched_rule.finish_reason
        else:
            latest_text = self._extract_latest_user_text(messages)
            word_count = len(latest_text.split())
            content = (
                f"[mock:{target_model}:{effective_prompt_version}] "
                f"Deterministic response for input ({word_count} words)."
            )
            tool_calls = []
            finish_reason = "stop"

        if max_tokens is not None and max_tokens > 0:
            words = content.split()
            if len(words) > max_tokens:
                content = " ".join(words[:max_tokens])
                finish_reason = "length"

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        timestamp = datetime.now(timezone.utc)

        prompt_tokens = sum(max(1, len(msg.content.split())) for msg in messages)
        completion_tokens = max(1, len(content.split())) if content else 0
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

        log_provider_call(
            provider=self.provider_name,
            model=target_model,
            prompt_version=effective_prompt_version,
            timestamp=timestamp,
            latency_ms=latency_ms,
            status="ok",
        )

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=target_model,
            prompt_version=effective_prompt_version,
            timestamp=timestamp,
            latency_ms=latency_ms,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            raw_metadata={
                "simulated_latency_ms": self.simulated_latency_ms,
                "temperature": temperature,
                "matched_rule": matched_rule.pattern if matched_rule else None,
            },
        )

    def _match_rule(
        self, messages: Sequence[Message], prompt_version: str
    ) -> MockRule | None:
        query = self._extract_latest_user_text(messages).lower()
        for rule in self.rules:
            if rule.prompt_version is not None and rule.prompt_version != prompt_version:
                continue
            if rule.pattern.lower() in query:
                return rule
        return None

    @staticmethod
    def _extract_latest_user_text(messages: Sequence[Message]) -> str:
        for message in reversed(messages):
            if message.role == "user":
                return message.content
        return messages[-1].content
