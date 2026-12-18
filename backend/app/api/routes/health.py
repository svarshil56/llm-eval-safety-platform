"""Health and sanitized runtime configuration routes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Query, Request

from backend.app.api.dependencies import (
    get_api_settings,
    get_api_storage,
    resolve_session_context,
)
from backend.app.schemas import HealthResponse, SafeSettingsResponse
from eval_platform.config import Settings
from eval_platform.storage import StorageError

router = APIRouter(prefix="/api", tags=["health-and-settings"])


@router.get("/health", response_model=HealthResponse)
def get_health(
    request: Request,
    db_path: str | None = Query(default=None),
) -> HealthResponse:
    """Return API readiness, active provider mode, and SQLite schema state."""
    settings = get_api_settings(db_path=db_path)
    ctx = resolve_session_context(request)
    db_file = Path(settings.database_path)
    schema_version: int | None = None
    db_status: str = "ok"
    if db_file.exists():
        try:
            storage = get_api_storage(db_path=str(db_file))
            schema_version = storage.initialize()
        except StorageError:
            db_status = "degraded"

    effective_mode = (
        ctx.provider
        if ctx.credential_source == "session" and ctx.provider
        else settings.resolve_provider_mode()
    )
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        effective_provider_mode=effective_mode,
        main_model=ctx.generation_model or settings.resolve_main_model(),
        judge_model=ctx.judge_model or settings.resolve_judge_model(),
        openrouter_api_key_configured=bool(ctx.openrouter_api_key or settings.has_openrouter_api_key()),
        openai_api_key_configured=bool(ctx.llm_api_key or settings.has_api_key()),
        database_path=str(settings.database_path),
        database_exists=db_file.exists(),
        schema_version=schema_version,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/settings", response_model=SafeSettingsResponse)
def get_safe_settings(
    request: Request,
    settings: Settings = Depends(get_api_settings),
) -> SafeSettingsResponse:
    """Expose sanitized backend configuration without ever returning API secrets."""
    ctx = resolve_session_context(request)
    effective_mode = (
        ctx.provider
        if ctx.credential_source == "session" and ctx.provider
        else settings.resolve_provider_mode()
    )
    return SafeSettingsResponse(
        app_env=settings.app_env,
        log_level=settings.log_level,
        effective_provider_mode=effective_mode,
        provider_mode=settings.provider_mode,
        llm_provider=settings.llm_provider,
        llm_mock_mode=settings.llm_mock_mode,
        main_model=ctx.generation_model or settings.resolve_main_model(),
        judge_model=ctx.judge_model or settings.resolve_judge_model(),
        openrouter_base_url=settings.openrouter_base_url,
        openrouter_model=settings.openrouter_model,
        openrouter_judge_model=settings.openrouter_judge_model,
        openrouter_max_tokens=settings.openrouter_max_tokens,
        openrouter_temperature=settings.openrouter_temperature,
        openrouter_max_retries=settings.openrouter_max_retries,
        llm_timeout_seconds=settings.llm_timeout_seconds,
        prompt_version=settings.prompt_version,
        mock_latency_ms=settings.mock_latency_ms,
        openrouter_api_key_configured=bool(ctx.openrouter_api_key or settings.has_openrouter_api_key()),
        api_key_configured=bool(ctx.llm_api_key or settings.has_api_key()),
        database_path=str(settings.database_path),
        database_exists=Path(settings.database_path).exists(),
        rag_top_k=settings.rag_top_k,
    )
