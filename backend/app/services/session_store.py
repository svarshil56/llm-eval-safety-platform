"""Isolated, ephemeral server-side session credential storage without persistence to disk."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, SecretStr

SESSION_COOKIE_NAME = "eval_studio_session"


def mask_api_key(raw_key: str | None) -> str | None:
    """Return a non-recoverable masked key preview (e.g. sk-or-...4f2a)."""
    if not raw_key or not raw_key.strip():
        return None
    cleaned = raw_key.strip()
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    prefix = cleaned[:6] if cleaned.startswith("sk-") else cleaned[:3]
    suffix = cleaned[-4:]
    return f"{prefix}...{suffix}"


class SessionRecord(BaseModel):
    """Per-session server-side credential and model preference state."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    provider: Literal["openrouter", "openai_compatible"] | None = None
    api_key: SecretStr | None = None
    masked_key: str | None = None
    generation_model: str | None = None
    judge_model: str | None = None
    env_fallback_disabled: bool = False
    created_at: datetime
    expires_at: datetime


class SessionCredentialStore:
    """In-memory, TTL-bounded, thread-safe credential store isolated by session ID."""

    def __init__(self, ttl_seconds: int = 14400) -> None:
        self._ttl_seconds = ttl_seconds
        self._lock = Lock()
        self._sessions: dict[str, SessionRecord] = {}

    def issue_session_id(self) -> str:
        """Generate a cryptographically random opaque session identifier."""
        return secrets.token_urlsafe(32)

    def _prune_expired_locked(self, now: datetime) -> None:
        expired = [sid for sid, rec in self._sessions.items() if rec.expires_at <= now]
        for sid in expired:
            self._sessions.pop(sid, None)

    def connect(
        self,
        session_id: str | None,
        *,
        provider: Literal["openrouter", "openai_compatible"],
        api_key: str,
        generation_model: str | None = None,
        judge_model: str | None = None,
    ) -> SessionRecord:
        """Store or replace credentials for an isolated user session."""
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("API key must not be empty.")

        now = datetime.now(timezone.utc)
        sid = session_id.strip() if session_id and session_id.strip() else self.issue_session_id()
        record = SessionRecord(
            session_id=sid,
            provider=provider,
            api_key=SecretStr(cleaned_key),
            masked_key=mask_api_key(cleaned_key),
            generation_model=generation_model.strip() if generation_model and generation_model.strip() else None,
            judge_model=judge_model.strip() if judge_model and judge_model.strip() else None,
            env_fallback_disabled=False,
            created_at=now,
            expires_at=now + timedelta(seconds=self._ttl_seconds),
        )
        with self._lock:
            self._prune_expired_locked(now)
            self._sessions[sid] = record
        return record

    def update_models(
        self,
        session_id: str | None,
        *,
        generation_model: str | None = None,
        judge_model: str | None = None,
    ) -> SessionRecord | None:
        """Update generation and/or judge model preferences for an active session."""
        if not session_id:
            return None
        now = datetime.now(timezone.utc)
        with self._lock:
            self._prune_expired_locked(now)
            existing = self._sessions.get(session_id)
            if existing is None:
                return None
            updated = existing.model_copy(
                update={
                    "generation_model": (
                        generation_model.strip()
                        if generation_model and generation_model.strip()
                        else existing.generation_model
                    ),
                    "judge_model": (
                        judge_model.strip()
                        if judge_model and judge_model.strip()
                        else existing.judge_model
                    ),
                    "expires_at": now + timedelta(seconds=self._ttl_seconds),
                }
            )
            self._sessions[session_id] = updated
            return updated

    def get(self, session_id: str | None) -> SessionRecord | None:
        """Return valid non-expired credentials for this session ID, or None."""
        if not session_id:
            return None
        now = datetime.now(timezone.utc)
        with self._lock:
            self._prune_expired_locked(now)
            rec = self._sessions.get(session_id)
            if rec is None or rec.expires_at <= now:
                self._sessions.pop(session_id, None)
                return None
            return rec

    def disconnect(self, session_id: str | None) -> SessionRecord:
        """Clear session credentials and disable developer .env fallback for this browser session."""
        now = datetime.now(timezone.utc)
        sid = session_id.strip() if session_id and session_id.strip() else self.issue_session_id()
        cleared = SessionRecord(
            session_id=sid,
            provider=None,
            api_key=None,
            masked_key=None,
            generation_model=None,
            judge_model=None,
            env_fallback_disabled=True,
            created_at=now,
            expires_at=now + timedelta(seconds=self._ttl_seconds),
        )
        with self._lock:
            self._prune_expired_locked(now)
            self._sessions[sid] = cleared
        return cleared


session_store = SessionCredentialStore()
