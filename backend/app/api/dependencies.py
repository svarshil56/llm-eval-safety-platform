"""FastAPI dependency providers, session credential resolution, and safe runtime helpers."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from fastapi import Request
from pydantic import BaseModel, ConfigDict, SecretStr

ROOT_DIR = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT_DIR / "src"
for _candidate in (str(ROOT_DIR), str(SRC_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from backend.app.config import build_runtime_settings, get_storage_service  # noqa: E402
from backend.app.services import SESSION_COOKIE_NAME, SessionRecord, mask_api_key, session_store  # noqa: E402
from eval_platform.config import Settings, get_settings  # noqa: E402
from eval_platform.storage import StorageService  # noqa: E402


class ResolvedSessionContext(BaseModel):
    """Per-request credential context never persisted to SQLite or logged."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = None
    session_record: SessionRecord | None = None
    credential_source: Literal["session", "env_fallback", "none"] = "none"
    provider: Literal["openrouter", "openai_compatible"] | None = None
    masked_key: str | None = None
    openrouter_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None
    generation_model: str | None = None
    judge_model: str | None = None


def extract_session_id(request: Request | None) -> str | None:
    """Read opaque session ID from HttpOnly cookie first, or X-Eval-Session header."""
    if request is None:
        return None
    cookie_sid = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_sid and cookie_sid.strip():
        return cookie_sid.strip()
    header_sid = request.headers.get("X-Eval-Session")
    if header_sid and header_sid.strip():
        return header_sid.strip()
    return None


def resolve_session_context(request: Request | None = None) -> ResolvedSessionContext:
    """Resolve active API key and model selection strictly for the caller's session."""
    base = get_settings()
    sid = extract_session_id(request)
    rec = session_store.get(sid) if sid else None

    if rec is not None and rec.api_key is not None and rec.provider is not None:
        return ResolvedSessionContext(
            session_id=rec.session_id,
            session_record=rec,
            credential_source="session",
            provider=rec.provider,
            masked_key=rec.masked_key,
            openrouter_api_key=rec.api_key if rec.provider == "openrouter" else None,
            llm_api_key=rec.api_key if rec.provider == "openai_compatible" else None,
            generation_model=rec.generation_model,
            judge_model=rec.judge_model,
        )

    # Optional developer .env fallback only when session did not explicitly disconnect.
    if rec is not None and rec.env_fallback_disabled:
        return ResolvedSessionContext(
            session_id=rec.session_id,
            session_record=rec,
            credential_source="none",
        )

    if base.has_openrouter_api_key() and base.openrouter_api_key is not None:
        raw = base.openrouter_api_key.get_secret_value()
        return ResolvedSessionContext(
            session_id=sid,
            session_record=rec,
            credential_source="env_fallback",
            provider="openrouter",
            masked_key=mask_api_key(raw),
            openrouter_api_key=base.openrouter_api_key,
            generation_model=base.openrouter_model,
            judge_model=base.openrouter_judge_model,
        )

    if base.has_api_key() and base.llm_api_key is not None:
        raw = base.llm_api_key.get_secret_value()
        return ResolvedSessionContext(
            session_id=sid,
            session_record=rec,
            credential_source="env_fallback",
            provider="openai_compatible",
            masked_key=mask_api_key(raw),
            llm_api_key=base.llm_api_key,
            generation_model=base.llm_model,
            judge_model=base.llm_model,
        )

    return ResolvedSessionContext(session_id=sid, session_record=rec, credential_source="none")


def get_api_settings(db_path: str | None = None) -> Settings:
    """Return validated runtime Settings from environment/.env with optional DB path override."""
    return build_runtime_settings(db_path=db_path)


def get_api_storage(db_path: str | None = None) -> StorageService:
    """Return initialized StorageService bound to configured SQLite DB."""
    return get_storage_service(db_path=db_path)


def build_override_settings(
    *,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] | None = None,
    llm_model: str | None = None,
    judge_model: str | None = None,
    prompt_version: str | None = None,
    db_path: str | None = None,
    session_ctx: ResolvedSessionContext | None = None,
) -> Settings:
    """Build safe runtime settings override using session credentials when present."""
    or_key: SecretStr | str | None = None
    oai_key: SecretStr | str | None = None
    effective_main = llm_model
    effective_judge = judge_model

    if session_ctx is not None:
        if session_ctx.credential_source == "session":
            # Strictly isolate session key; never fall back to .env when session holds credentials or disconnected.
            or_key = session_ctx.openrouter_api_key or ""
            oai_key = session_ctx.llm_api_key or ""
        elif session_ctx.session_record and session_ctx.session_record.env_fallback_disabled:
            or_key = ""
            oai_key = ""
        if not effective_main and session_ctx.generation_model:
            effective_main = session_ctx.generation_model
        if not effective_judge and session_ctx.judge_model:
            effective_judge = session_ctx.judge_model

    return build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=effective_main,
        judge_model=effective_judge,
        prompt_version=prompt_version,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )


def get_base_settings() -> Settings:
    """Return raw Settings dependency for FastAPI injection."""
    return get_settings()
