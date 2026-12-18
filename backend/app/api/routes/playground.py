"""Interactive Model Playground and side-by-side 2-model comparison endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request

from backend.app.api.dependencies import (
    ResolvedSessionContext,
    build_override_settings,
    resolve_session_context,
)
from backend.app.schemas import (
    PlaygroundCompareRequest,
    PlaygroundGenerateRequest,
    PlaygroundOutputItem,
)
from backend.app.services import openrouter_catalog
from eval_platform.providers import (
    Message,
    OpenRouterProvider,
    ProviderError,
    create_provider,
)

router = APIRouter(prefix="/api/playground", tags=["playground"])


def _run_single_playground(
    *,
    provider_mode: Literal["mock", "openrouter", "openai_compatible"],
    model_name: str | None,
    system_prompt: str,
    prompt: str,
    temperature: float,
    max_tokens: int | None,
    ctx: ResolvedSessionContext,
) -> PlaygroundOutputItem:
    target_model = (model_name or "").strip() or None
    runtime = build_override_settings(
        provider_mode=provider_mode,
        llm_model=target_model,
        session_ctx=ctx,
    )
    provider = (
        OpenRouterProvider.from_settings(runtime, model_override=target_model)
        if provider_mode == "openrouter"
        else create_provider(runtime)
    )
    messages: list[Message] = []
    if system_prompt.strip():
        messages.append(Message(role="system", content=system_prompt.strip()))
    messages.append(Message(role="user", content=prompt))

    if isinstance(provider, OpenRouterProvider):
        resp = provider.generate(
            messages,
            model=target_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        resp = provider.generate(messages, model=target_model)

    usage = resp.usage
    cost_usd = resp.cost_usd
    cost_source: Literal["api_usage", "catalog_estimate", "unavailable"] = "unavailable"
    if cost_usd is not None:
        cost_source = "api_usage"
    elif (
        provider_mode == "openrouter"
        and usage is not None
        and usage.prompt_tokens is not None
        and usage.completion_tokens is not None
    ):
        meta = openrouter_catalog.find_model(resp.model, base_url=runtime.openrouter_base_url)
        if meta and meta.prompt_price_per_token is not None and meta.completion_price_per_token is not None:
            cost_usd = round(
                usage.prompt_tokens * meta.prompt_price_per_token
                + usage.completion_tokens * meta.completion_price_per_token,
                8,
            )
            cost_source = "catalog_estimate"

    return PlaygroundOutputItem(
        provider=resp.provider,
        model=resp.model,
        is_mock=(resp.provider == "mock"),
        content=resp.content,
        finish_reason=resp.finish_reason,
        latency_ms=round(resp.latency_ms, 3),
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        total_tokens=usage.total_tokens if usage else None,
        cost_usd=cost_usd,
        cost_source=cost_source,
    )


@router.post("/generate", response_model=PlaygroundOutputItem)
def playground_generate(
    payload: PlaygroundGenerateRequest,
    request: Request,
) -> PlaygroundOutputItem:
    """Send an ad-hoc prompt to a chosen model without saving an experiment."""
    ctx = resolve_session_context(request)
    return _run_single_playground(
        provider_mode=payload.provider_mode,
        model_name=payload.model_name,
        system_prompt=payload.system_prompt,
        prompt=payload.prompt,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        ctx=ctx,
    )


@router.post("/compare")
def playground_compare(payload: PlaygroundCompareRequest, request: Request):
    """Compare two selected models side-by-side on the identical prompt."""
    ctx = resolve_session_context(request)

    def _safe_side(
        mode: Literal["mock", "openrouter", "openai_compatible"],
        model: str | None,
    ) -> PlaygroundOutputItem:
        try:
            return _run_single_playground(
                provider_mode=mode,
                model_name=model,
                system_prompt=payload.system_prompt,
                prompt=payload.prompt,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
                ctx=ctx,
            )
        except ProviderError as exc:
            return PlaygroundOutputItem(
                provider=mode,
                model=model or mode,
                is_mock=(mode == "mock"),
                content=None,
                latency_ms=0.0,
                cost_source="unavailable",
                error=str(exc),
            )

    left = _safe_side(payload.left_provider_mode, payload.left_model)
    right = _safe_side(payload.right_provider_mode, payload.right_model)
    return {
        "prompt": payload.prompt,
        "left": left.model_dump(mode="json"),
        "right": right.model_dump(mode="json"),
    }
