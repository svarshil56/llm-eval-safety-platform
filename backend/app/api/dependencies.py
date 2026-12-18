"""FastAPI dependency providers and safe runtime helpers."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

ROOT_DIR = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT_DIR / "src"
for _candidate in (str(ROOT_DIR), str(SRC_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from app.config import build_runtime_settings, get_storage_service  # noqa: E402
from eval_platform.config import Settings, get_settings  # noqa: E402
from eval_platform.storage import StorageService  # noqa: E402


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
) -> Settings:
    """Build safe runtime settings override without touching secrets."""
    return build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=llm_model,
        judge_model=judge_model,
        prompt_version=prompt_version,
        db_path=db_path,
    )


def get_base_settings() -> Settings:
    """Return raw Settings dependency for FastAPI injection."""
    return get_settings()
