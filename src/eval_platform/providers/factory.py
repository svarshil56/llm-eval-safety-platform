"""Factory for instantiating the configured main or judge LLM provider."""

from __future__ import annotations

import httpx

from eval_platform.config import Settings, get_settings
from eval_platform.providers.base import LLMProvider, ProviderConfigError
from eval_platform.providers.mock import MockLLMProvider
from eval_platform.providers.openai_compatible import OpenAICompatibleProvider
from eval_platform.providers.openrouter import OpenRouterProvider


def create_provider(
    settings: Settings | None = None,
    *,
    client: httpx.Client | None = None,
    model_override: str | None = None,
) -> LLMProvider:
    """Create MockLLMProvider, OpenAICompatibleProvider, or OpenRouterProvider from Settings."""
    active_settings = settings or get_settings()
    mode = active_settings.resolve_provider_mode()

    if mode == "mock":
        target_model = (
            model_override.strip()
            if model_override and model_override.strip()
            else active_settings.llm_model
        )
        return MockLLMProvider(
            default_model=target_model,
            simulated_latency_ms=active_settings.mock_latency_ms,
            default_prompt_version=active_settings.prompt_version,
        )

    if mode == "openai_compatible":
        effective = (
            active_settings.model_copy(update={"llm_model": model_override.strip()})
            if model_override and model_override.strip()
            else active_settings
        )
        return OpenAICompatibleProvider.from_settings(effective, client=client)

    if mode == "openrouter":
        return OpenRouterProvider.from_settings(
            active_settings,
            model_override=model_override,
            client=client,
        )

    raise ProviderConfigError(f"Unsupported provider mode: {mode}")


def create_judge_provider(
    settings: Settings | None = None,
    *,
    client: httpx.Client | None = None,
    model_override: str | None = None,
) -> LLMProvider:
    """Create the provider configured for independent LLM-as-a-Judge execution."""
    active_settings = settings or get_settings()
    mode = active_settings.resolve_provider_mode()
    judge_model = (
        model_override.strip()
        if model_override and model_override.strip()
        else active_settings.resolve_judge_model()
    )
    if mode == "openrouter":
        return OpenRouterProvider.from_settings(
            active_settings,
            model_override=judge_model,
            client=client,
        )
    return create_provider(
        active_settings,
        client=client,
        model_override=judge_model if mode != "mock" else None,
    )
