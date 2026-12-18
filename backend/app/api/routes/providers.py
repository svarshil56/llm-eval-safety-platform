"""Session-isolated provider connection, testing, and dynamic OpenRouter model catalog routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import SecretStr

from backend.app.api.dependencies import (
    build_override_settings,
    get_api_settings,
    resolve_session_context,
)
from backend.app.schemas import (
    ModelCatalogItem,
    ModelsCatalogResponse,
    ProviderConnectRequest,
    ProviderModelsUpdateRequest,
    ProviderStatusResponse,
    ProviderTestRequest,
    ProviderTestResponse,
)
from backend.app.services import (
    SESSION_COOKIE_NAME,
    openrouter_catalog,
    session_store,
)
from eval_platform.providers import (
    Message,
    OpenRouterProvider,
    ProviderError,
    create_provider,
)

router = APIRouter(prefix="/api/providers", tags=["providers"])


def _set_session_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_id,
        httponly=True,
        samesite="lax",
        max_age=14400,
        path="/",
    )


def _status_from_context(request: Request) -> ProviderStatusResponse:
    base = get_api_settings()
    ctx = resolve_session_context(request)
    connected = ctx.credential_source in {"session", "env_fallback"}
    return ProviderStatusResponse(
        connected=connected,
        credential_source=ctx.credential_source,
        provider=ctx.provider,
        masked_key=ctx.masked_key,
        generation_model=ctx.generation_model or base.openrouter_model,
        judge_model=ctx.judge_model or base.openrouter_judge_model,
        expires_at=ctx.session_record.expires_at if ctx.session_record else None,
        base_url=base.openrouter_base_url,
    )


@router.get("/status", response_model=ProviderStatusResponse)
def get_provider_status(request: Request) -> ProviderStatusResponse:
    """Return masked connection state for the current user session."""
    return _status_from_context(request)


@router.post("/connect", response_model=ProviderStatusResponse)
def connect_provider(
    payload: ProviderConnectRequest,
    request: Request,
    response: Response,
) -> ProviderStatusResponse:
    """Store an API key into an isolated, ephemeral server-side session."""
    base = get_api_settings()
    existing_ctx = resolve_session_context(request)

    if payload.verify_connection:
        probe_model = (
            (payload.generation_model or "").strip() or base.openrouter_model
            if payload.provider == "openrouter"
            else base.llm_model
        )
        runtime_settings = build_override_settings(
            provider_mode=payload.provider,
            llm_model=probe_model,
        ).model_copy(
            update={
                "openrouter_api_key": (
                    SecretStr(payload.api_key.strip())
                    if payload.provider == "openrouter"
                    else None
                ),
                "llm_api_key": (
                    SecretStr(payload.api_key.strip())
                    if payload.provider == "openai_compatible"
                    else None
                ),
            }
        )
        probe_provider = (
            OpenRouterProvider.from_settings(runtime_settings, model_override=probe_model)
            if payload.provider == "openrouter"
            else create_provider(runtime_settings)
        )
        probe_provider.generate([Message(role="user", content="Reply with OK.")], max_tokens=16)

    rec = session_store.connect(
        existing_ctx.session_id,
        provider=payload.provider,
        api_key=payload.api_key,
        generation_model=payload.generation_model or base.openrouter_model,
        judge_model=payload.judge_model or base.openrouter_judge_model,
    )
    _set_session_cookie(response, rec.session_id)
    return ProviderStatusResponse(
        connected=True,
        credential_source="session",
        provider=rec.provider,
        masked_key=rec.masked_key,
        generation_model=rec.generation_model,
        judge_model=rec.judge_model,
        expires_at=rec.expires_at,
        base_url=base.openrouter_base_url,
    )


@router.post("/models/select", response_model=ProviderStatusResponse)
def update_selected_models(
    payload: ProviderModelsUpdateRequest,
    request: Request,
    response: Response,
) -> ProviderStatusResponse:
    """Update the session's active generation and independent judge models."""
    ctx = resolve_session_context(request)
    if ctx.session_record and ctx.credential_source == "session":
        updated = session_store.update_models(
            ctx.session_id,
            generation_model=payload.generation_model,
            judge_model=payload.judge_model,
        )
        if updated:
            _set_session_cookie(response, updated.session_id)
            return ProviderStatusResponse(
                connected=True,
                credential_source="session",
                provider=updated.provider,
                masked_key=updated.masked_key,
                generation_model=updated.generation_model,
                judge_model=updated.judge_model,
                expires_at=updated.expires_at,
                base_url=get_api_settings().openrouter_base_url,
            )
    raise HTTPException(
        status_code=400,
        detail="Connect an API key in this session first to save session model defaults.",
    )


@router.post("/disconnect", response_model=ProviderStatusResponse)
def disconnect_provider(request: Request, response: Response) -> ProviderStatusResponse:
    """Clear session credentials immediately without retaining secrets."""
    ctx = resolve_session_context(request)
    cleared = session_store.disconnect(ctx.session_id)
    _set_session_cookie(response, cleared.session_id)
    return ProviderStatusResponse(
        connected=False,
        credential_source="none",
        provider=None,
        masked_key=None,
        generation_model=None,
        judge_model=None,
        expires_at=cleared.expires_at,
        base_url=get_api_settings().openrouter_base_url,
    )


@router.post("/test", response_model=ProviderTestResponse)
def test_provider_connection(
    payload: ProviderTestRequest,
    request: Request,
) -> ProviderTestResponse:
    """Probe connectivity using either supplied override key or isolated session credentials."""
    base = get_api_settings()
    ctx = resolve_session_context(request)

    if payload.provider_mode == "mock":
        provider = create_provider(build_override_settings(provider_mode="mock"))
    else:
        default_slug = (
            (ctx.judge_model or base.openrouter_judge_model)
            if payload.role == "judge"
            else (ctx.generation_model or base.openrouter_model)
        )
        selected_model = (payload.model_name or "").strip() or default_slug
        runtime_settings = build_override_settings(
            provider_mode=payload.provider_mode,
            llm_model=selected_model,
            judge_model=selected_model,
            session_ctx=ctx,
        )
        if payload.api_key_override and payload.api_key_override.strip():
            raw = payload.api_key_override.strip()
            runtime_settings = runtime_settings.model_copy(
                update={
                    "openrouter_api_key": SecretStr(raw) if payload.provider_mode == "openrouter" else runtime_settings.openrouter_api_key,
                    "llm_api_key": SecretStr(raw) if payload.provider_mode == "openai_compatible" else runtime_settings.llm_api_key,
                }
            )
        provider = (
            OpenRouterProvider.from_settings(runtime_settings, model_override=selected_model)
            if payload.provider_mode == "openrouter"
            else create_provider(runtime_settings)
        )

    resp = provider.generate(
        [
            Message(role="system", content="Respond concisely and accurately."),
            Message(role="user", content=payload.prompt),
        ]
    )
    usage = resp.usage
    return ProviderTestResponse(
        success=True,
        provider=resp.provider,
        model=resp.model,
        is_mock=(resp.provider == "mock"),
        latency_ms=round(resp.latency_ms, 3),
        response_preview=resp.content,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        total_tokens=usage.total_tokens if usage else None,
        cost_usd=resp.cost_usd,
        error_message=None,
    )


@router.get("/models", response_model=ModelsCatalogResponse)
def list_dynamic_models(
    request: Request,
    refresh: bool = Query(default=False),
) -> ModelsCatalogResponse:
    """Fetch live OpenRouter models dynamically plus the offline mock model."""
    base = get_api_settings()
    ctx = resolve_session_context(request)
    has_or_key = ctx.openrouter_api_key is not None
    has_oai_key = ctx.llm_api_key is not None

    mock_item = ModelCatalogItem(
        id="mock-default",
        label="Offline Mock Model (Deterministic)",
        name="Offline Mock Simulator",
        provider="mock",
        role="both",
        description="Zero-cost deterministic simulator for offline evaluation and automated tests.",
        requires_api_key=False,
        available=True,
        is_mock=True,
        is_free=True,
        capabilities=["chat", "json_mode", "tools"],
        supports_json_mode=True,
        supports_tools=True,
    )

    items: list[ModelCatalogItem] = [mock_item]
    catalog_source: str = "configured_fallback"
    catalog_error: str | None = None

    try:
        dynamic = openrouter_catalog.list_models(
            base_url=base.openrouter_base_url,
            api_key=ctx.openrouter_api_key,
            force_refresh=refresh,
        )
        catalog_source = "openrouter_live"
        for m in dynamic:
            items.append(
                ModelCatalogItem(
                    id=m.id,
                    label=f"{m.name} ({m.id})",
                    name=m.name,
                    provider="openrouter",
                    role="both",
                    description=m.description or f"Provider: {m.provider}",
                    requires_api_key=True,
                    available=has_or_key,
                    is_mock=False,
                    context_length=m.context_length,
                    prompt_price_per_million=m.prompt_price_per_million,
                    completion_price_per_million=m.completion_price_per_million,
                    is_free=m.is_free,
                    capabilities=m.capabilities,
                    supports_json_mode=m.supports_json_mode,
                    supports_tools=m.supports_tools,
                )
            )
    except ProviderError as exc:
        catalog_error = str(exc)
        items.append(
            ModelCatalogItem(
                id=ctx.generation_model or base.openrouter_model,
                label=f"OpenRouter Main · {ctx.generation_model or base.openrouter_model}",
                name=ctx.generation_model or base.openrouter_model,
                provider="openrouter",
                role="main",
                description="Fallback configured main model (OpenRouter /models unreachable right now).",
                requires_api_key=True,
                available=has_or_key,
                is_mock=False,
                is_free=(ctx.generation_model or base.openrouter_model).endswith(":free"),
                capabilities=["chat"],
            )
        )
        if (ctx.judge_model or base.openrouter_judge_model) != (
            ctx.generation_model or base.openrouter_model
        ):
            j_id = ctx.judge_model or base.openrouter_judge_model
            items.append(
                ModelCatalogItem(
                    id=j_id,
                    label=f"OpenRouter Judge · {j_id}",
                    name=j_id,
                    provider="openrouter",
                    role="judge",
                    description="Fallback configured independent judge model.",
                    requires_api_key=True,
                    available=has_or_key,
                    is_mock=False,
                    is_free=j_id.endswith(":free"),
                    capabilities=["chat"],
                )
            )

    if has_oai_key:
        items.append(
            ModelCatalogItem(
                id=base.llm_model if base.llm_model != "mock-default" else "gpt-4o-mini",
                label="OpenAI-Compatible Endpoint",
                name="OpenAI-Compatible Model",
                provider="openai_compatible",
                role="both",
                description="Generic OpenAI-compatible HTTP endpoint.",
                requires_api_key=True,
                available=True,
                is_mock=False,
                capabilities=["chat"],
            )
        )

    effective_mode = (
        ctx.provider
        if ctx.credential_source == "session" and ctx.provider
        else base.resolve_provider_mode()
    )
    return ModelsCatalogResponse(
        effective_provider_mode=effective_mode,
        catalog_source=catalog_source,  # type: ignore[arg-type]
        total_count=len(items),
        catalog_error=catalog_error,
        models=items,
    )


legacy_models_router = APIRouter(prefix="/api", tags=["providers"])


@legacy_models_router.get("/models", response_model=ModelsCatalogResponse)
def list_models_alias(
    request: Request,
    refresh: bool = Query(default=False),
) -> ModelsCatalogResponse:
    """Backward-compatible alias delegating to dynamic /api/providers/models."""
    return list_dynamic_models(request=request, refresh=refresh)
