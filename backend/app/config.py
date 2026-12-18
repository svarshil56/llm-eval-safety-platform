"""Backend runtime configuration, safe settings construction, and path helpers."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import SecretStr

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
for _candidate in (str(ROOT_DIR), str(SRC_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from eval_platform.config import Settings, get_settings  # noqa: E402
from eval_platform.storage import StorageService  # noqa: E402

DATASETS_DIR = ROOT_DIR / "data" / "datasets"
DEFAULT_REPORTS_DIR = ROOT_DIR / "reports"


def build_runtime_settings(
    *,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] | None = None,
    llm_model: str | None = None,
    judge_model: str | None = None,
    prompt_version: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: SecretStr | str | None = None,
    llm_api_key: SecretStr | str | None = None,
) -> Settings:
    """Create a validated Settings copy overriding UI selections and optional session credentials."""
    base = get_settings()
    updates: dict[str, object] = {}
    effective_mode = provider_mode or base.resolve_provider_mode()
    if provider_mode is not None:
        updates["provider_mode"] = provider_mode
        updates["llm_provider"] = provider_mode
        updates["llm_mock_mode"] = provider_mode == "mock"
    if llm_model and llm_model.strip():
        if effective_mode == "openrouter":
            updates["openrouter_model"] = llm_model.strip()
        else:
            updates["llm_model"] = llm_model.strip()
    elif provider_mode == "mock" and base.provider_mode != "mock":
        updates["llm_model"] = "mock-default"
    if judge_model and judge_model.strip() and effective_mode == "openrouter":
        updates["openrouter_judge_model"] = judge_model.strip()
    if prompt_version and prompt_version.strip():
        updates["prompt_version"] = prompt_version.strip()
    if db_path is not None and str(db_path).strip():
        updates["database_path"] = Path(str(db_path).strip())
    if openrouter_api_key is not None:
        updates["openrouter_api_key"] = (
            openrouter_api_key
            if isinstance(openrouter_api_key, SecretStr)
            else SecretStr(openrouter_api_key)
        )
    if llm_api_key is not None:
        updates["llm_api_key"] = (
            llm_api_key
            if isinstance(llm_api_key, SecretStr)
            else SecretStr(llm_api_key)
        )
    return base.model_copy(update=updates)


def get_storage_service(db_path: str | Path | None = None) -> StorageService:
    """Initialize and return a StorageService bound to the configured SQLite database."""
    settings = build_runtime_settings(db_path=db_path)
    return StorageService.from_settings(settings, db_path=settings.database_path)


def discover_dataset_files(kind: Literal["eval", "safety", "calibration", "all"] = "all") -> list[Path]:
    """List real dataset files in data/datasets matching the requested workflow."""
    if not DATASETS_DIR.exists():
        return []
    candidates = sorted(
        p for p in DATASETS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jsonl", ".csv"}
    )
    if kind == "all":
        return candidates
    if kind == "safety":
        return [
            p
            for p in candidates
            if "safety" in p.stem.lower() and "multiturn" not in p.stem.lower()
        ]
    if kind == "calibration":
        return [p for p in candidates if "calibration" in p.stem.lower()]
    return [
        p
        for p in candidates
        if "safety" not in p.stem.lower() and "calibration" not in p.stem.lower()
    ]
