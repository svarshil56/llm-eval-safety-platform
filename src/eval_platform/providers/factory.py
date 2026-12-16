"""Factory for instantiating the configured LLM provider."""

from __future__ import annotations

import httpx

from eval_platform.config import Settings, get_settings
from eval_platform.providers.base import LLMProvider, ProviderConfigError
from eval_platform.providers.mock import MockLLMProvider
from eval_platform.providers.openai_compatible import OpenAICompatibleProvider


def create_provider(
    settings: Settings | None = None,
    *,
    client: httpx.Client | None = None,
) -> LLMProvider:
    """Create a MockLLMProvider or OpenAICompatibleProvider from Settings."""
    active_settings = settings or get_settings()

    if active_settings.provider_mode == "mock":
        return MockLLMProvider(
            default_model=active_settings.llm_model,
            simulated_latency_ms=active_settings.mock_latency_ms,
            default_prompt_version=active_settings.prompt_version,
        )

    if active_settings.provider_mode == "openai_compatible":
        return OpenAICompatibleProvider.from_settings(active_settings, client=client)

    raise ProviderConfigError(f"Unsupported provider_mode: {active_settings.provider_mode}")
