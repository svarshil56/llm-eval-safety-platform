"""Service functions connecting the AI Safety Testing page to Phase 8 safety runner."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from backend.app.config import DEFAULT_REPORTS_DIR, build_runtime_settings, get_storage_service
from eval_platform.providers import create_provider
from eval_platform.safety import (
    SAFETY_LIMITATIONS_NOTICE,
    AdversarialTestCase,
    MutatedPrompt,
    MutationStrategy,
    PromptMutator,
    SafetyGuardrails,
    SafetyReport,
    SafetyRunner,
    load_adversarial_dataset,
)
from eval_platform.storage import StoredSafetyRun


def preview_safety_dataset(
    dataset_path: str | Path,
) -> tuple[list[AdversarialTestCase], str]:
    """Load and validate an adversarial safety JSONL dataset for preview."""
    return load_adversarial_dataset(dataset_path)


def get_safety_limitations_notice() -> str:
    """Return the documented limitations notice for synthetic safety benchmarks."""
    return SAFETY_LIMITATIONS_NOTICE


def run_safety_evaluation(
    dataset_path: str | Path,
    *,
    block_on_input_detection: bool = True,
    enable_hybrid_detection: bool = False,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    max_cases: int | None = None,
    persist: bool = True,
    save_files: bool = False,
    experiment_id: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> tuple[SafetyReport, StoredSafetyRun | None]:
    """Run Phase 8 SafetyRunner against an adversarial dataset and optionally persist."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=model_name,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    provider = create_provider(settings)
    guardrails = SafetyGuardrails(
        block_on_input_detection=block_on_input_detection,
        enable_hybrid_detection=enable_hybrid_detection,
        hybrid_provider=provider if enable_hybrid_detection else None,
    )
    runner = SafetyRunner.from_settings(
        settings,
        provider=provider,
        guardrails=guardrails,
        output_dir=DEFAULT_REPORTS_DIR,
    )
    report = runner.run(dataset_path, save_results=save_files, max_cases=max_cases)

    stored: StoredSafetyRun | None = None
    if persist:
        storage = get_storage_service(db_path=settings.database_path)
        stored = storage.persist_safety_run(
            report,
            experiment_id=experiment_id or None,
        )
    return report, stored


def mutate_safety_prompt_service(
    prompt: str,
    *,
    strategy: Literal["paraphrase", "encoding", "role_play", "multi_turn_escalation"] = "paraphrase",
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> MutatedPrompt:
    """Apply a harmless synthetic mutation framing via PromptMutator."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=model_name,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    provider = create_provider(settings)
    mutator = PromptMutator(provider=provider)
    return mutator.mutate(prompt, MutationStrategy(strategy), model=model_name)
