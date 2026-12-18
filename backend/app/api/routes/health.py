"""Health, safe runtime settings, model catalog, and provider connectivity probe routes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import (
    build_override_settings,
    get_api_settings,
    get_api_storage,
)
from backend.app.schemas import (
    HealthResponse,
    ModelCatalogItem,
    ModelsCatalogResponse,
    ProviderTestRequest,
    ProviderTestResponse,
    SafeSettingsResponse,
)
from eval_platform.config import Settings
from eval_platform.providers import (
    Message,
    OpenRouterProvider,
    create_provider,
)
from eval_platform.storage import StorageError

router = APIRouter(prefix="/api", tags=["health-and-providers"])


@router.get("/health", response_model=HealthResponse)
def get_health(db_path: str | None = Query(default=None)) -> HealthResponse:
    """Return API readiness, active provider mode, and SQLite schema state."""
    settings = get_api_settings(db_path=db_path)
    db_file = Path(settings.database_path)
    schema_version: int | None = None
    db_status: str = "ok"
    if db_file.exists():
        try:
            storage = get_api_storage(db_path=str(db_file))
            schema_version = storage.initialize()
        except StorageError:
            db_status = "degraded"

    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        effective_provider_mode=settings.resolve_provider_mode(),
        main_model=settings.resolve_main_model(),
        judge_model=settings.resolve_judge_model(),
        openrouter_api_key_configured=settings.has_openrouter_api_key(),
        openai_api_key_configured=settings.has_api_key(),
        database_path=str(settings.database_path),
        database_exists=db_file.exists(),
        schema_version=schema_version,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/settings", response_model=SafeSettingsResponse)
def get_safe_settings(
    settings: Settings = Depends(get_api_settings),
) -> SafeSettingsResponse:
    """Expose sanitized backend configuration without ever returning API secrets."""
    return SafeSettingsResponse(
        app_env=settings.app_env,
        log_level=settings.log_level,
        effective_provider_mode=settings.resolve_provider_mode(),
        provider_mode=settings.provider_mode,
        llm_provider=settings.llm_provider,
        llm_mock_mode=settings.llm_mock_mode,
        main_model=settings.resolve_main_model(),
        judge_model=settings.resolve_judge_model(),
        openrouter_base_url=settings.openrouter_base_url,
        openrouter_model=settings.openrouter_model,
        openrouter_judge_model=settings.openrouter_judge_model,
        openrouter_max_tokens=settings.openrouter_max_tokens,
        openrouter_temperature=settings.openrouter_temperature,
        openrouter_max_retries=settings.openrouter_max_retries,
        llm_timeout_seconds=settings.llm_timeout_seconds,
        prompt_version=settings.prompt_version,
        mock_latency_ms=settings.mock_latency_ms,
        openrouter_api_key_configured=settings.has_openrouter_api_key(),
        api_key_configured=settings.has_api_key(),
        database_path=str(settings.database_path),
        database_exists=Path(settings.database_path).exists(),
        rag_top_k=settings.rag_top_k,
    )


@router.get("/models", response_model=ModelsCatalogResponse)
def list_models(
    settings: Settings = Depends(get_api_settings),
) -> ModelsCatalogResponse:
    """Return configured mock and live provider model entries."""
    has_or_key = settings.has_openrouter_api_key()
    has_oai_key = settings.has_api_key()

    items: list[ModelCatalogItem] = [
        ModelCatalogItem(
            id="mock-default",
            label="Offline Mock Model (Deterministic)",
            provider="mock",
            role="both",
            description="Zero-cost deterministic rule-based simulator for offline testing and demos.",
            requires_api_key=False,
            available=True,
            is_mock=True,
        ),
        ModelCatalogItem(
            id=settings.openrouter_model,
            label=f"OpenRouter Main · {settings.openrouter_model}",
            provider="openrouter",
            role="main",
            description="Configured OPENROUTER_MODEL for live generation, RAG QA, and safety testing.",
            requires_api_key=True,
            available=has_or_key,
            is_mock=False,
        ),
    ]
    if settings.openrouter_judge_model != settings.openrouter_model:
        items.append(
            ModelCatalogItem(
                id=settings.openrouter_judge_model,
                label=f"OpenRouter Judge · {settings.openrouter_judge_model}",
                provider="openrouter",
                role="judge",
                description="Independent OPENROUTER_JUDGE_MODEL used for rubric-based quality scoring.",
                requires_api_key=True,
                available=has_or_key,
                is_mock=False,
            )
        )
    else:
        items[-1] = items[-1].model_copy(update={"role": "both"})

    items.append(
        ModelCatalogItem(
            id=settings.llm_model if settings.llm_model != "mock-default" else "gpt-4o-mini",
            label="OpenAI-Compatible Endpoint",
            provider="openai_compatible",
            role="both",
            description="Generic OpenAI-compatible HTTP endpoint configured via LLM_BASE_URL + LLM_API_KEY.",
            requires_api_key=True,
            available=has_oai_key,
            is_mock=False,
        )
    )

    return ModelsCatalogResponse(
        effective_provider_mode=settings.resolve_provider_mode(),
        models=items,
    )


@router.post("/providers/test", response_model=ProviderTestResponse)
def test_provider_connection(payload: ProviderTestRequest) -> ProviderTestResponse:
    """Probe the requested provider/model connectivity without mock fallback on error."""
    base = get_api_settings()
    selected_model = (payload.model_name or "").strip() or None
    if payload.provider_mode == "openrouter":
        default_slug = (
            base.openrouter_judge_model if payload.role == "judge" else base.openrouter_model
        )
        runtime_settings = build_override_settings(
            provider_mode="openrouter",
            llm_model=selected_model or default_slug,
            judge_model=selected_model or base.openrouter_judge_model,
        )
        provider = OpenRouterProvider.from_settings(
            runtime_settings,
            model_override=selected_model or default_slug,
        )
    else:
        runtime_settings = build_override_settings(
            provider_mode=payload.provider_mode,
            llm_model=selected_model,
        )
        provider = create_provider(runtime_settings)

    response = provider.generate(
        [
            Message(role="system", content="Respond concisely and accurately."),
            Message(role="user", content=payload.prompt),
        ]
    )
    usage = response.usage
    return ProviderTestResponse(
        success=True,
        provider=response.provider,
        model=response.model,
        is_mock=(response.provider == "mock"),
        latency_ms=round(response.latency_ms, 3),
        response_preview=response.content,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        total_tokens=usage.total_tokens if usage else None,
        cost_usd=response.cost_usd,
        error_message=None,
    )
