"""Service functions connecting the Evaluation Intelligence dashboard page to Modules 1-5."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from backend.app.config import build_runtime_settings, get_storage_service
from eval_platform.datasets import load_dataset
from eval_platform.evaluation.runner import DefaultEvalApplication
from eval_platform.intelligence import (
    ConfidenceCalibrationReport,
    ConfidenceSample,
    ConfidenceSource,
    FailureAnalysisReport,
    FailureCategory,
    FailureReviewRecord,
    MetamorphicReport,
    MetamorphicTransformType,
    RawConfidenceCandidate,
    RegressionReport,
    RegressionThresholds,
    ReviewStatus,
    analyze_confidence_dataset,
    analyze_failures,
    analyze_persisted_run_confidence,
    compute_confidence_calibration,
    extract_valid_confidence_samples,
    run_metamorphic_suite,
    run_regression_analysis,
    save_failure_review,
)
from eval_platform.judge import create_judge
from eval_platform.safety import (
    MultiTurnSafetyReport,
    MultiTurnSafetyRunner,
    SafetyGuardrails,
)
from eval_platform.storage import StoredMetamorphicRun, StoredMultiTurnSafetyRun


def run_regression_service(
    baseline_run_id: str,
    candidate_run_id: str,
    *,
    max_pass_rate_drop: float = 0.05,
    max_new_failures: int = 0,
    max_judge_score_drop: float = 0.5,
    max_asr_increase: float = 0.02,
    require_statistical_significance: bool = False,
    db_path: str | Path | None = None,
) -> RegressionReport:
    """Run automated regression gate analysis between two persisted SQLite runs."""
    storage = get_storage_service(db_path=db_path)
    thresholds = RegressionThresholds(
        max_pass_rate_drop=max_pass_rate_drop,
        max_new_failures=max_new_failures,
        max_judge_score_drop=max_judge_score_drop,
        max_asr_increase=max_asr_increase,
        require_statistical_significance=require_statistical_significance,
    )
    return run_regression_analysis(
        storage,
        baseline_run_id,
        candidate_run_id,
        thresholds=thresholds,
    )


def analyze_failures_service(
    *,
    run_ids: list[str] | None = None,
    use_judge: bool = False,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    judge_model_name: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> FailureAnalysisReport:
    """Classify and group failures across persisted runs with optional judge hypotheses."""
    storage = get_storage_service(db_path=db_path)
    judge = None
    if use_judge:
        settings = build_runtime_settings(
            provider_mode=provider_mode,
            judge_model=judge_model_name,
            db_path=db_path,
            openrouter_api_key=openrouter_api_key,
            llm_api_key=llm_api_key,
        )
        judge = create_judge(settings, model_override=judge_model_name)
    return analyze_failures(storage, run_ids=run_ids or None, judge=judge)


def update_failure_review_service(
    *,
    run_id: str,
    test_case_id: str,
    review_status: ReviewStatus,
    reviewed_category: FailureCategory | None = None,
    reviewer_notes: str = "",
    db_path: str | Path | None = None,
) -> FailureReviewRecord:
    """Persist human review status/notes for an individual failure record."""
    storage = get_storage_service(db_path=db_path)
    return save_failure_review(
        storage,
        run_id=run_id,
        test_case_id=test_case_id,
        review_status=review_status,
        reviewed_category=reviewed_category,
        reviewer_notes=reviewer_notes,
    )


def run_metamorphic_service(
    dataset_path: str | Path,
    *,
    transforms: list[MetamorphicTransformType] | None = None,
    max_cases: int = 3,
    use_judge: bool = False,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    persist: bool = True,
    experiment_id: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> tuple[MetamorphicReport, StoredMetamorphicRun | None]:
    """Execute metamorphic robustness testing across dataset subsets and optionally persist."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=model_name,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    dataset = load_dataset(dataset_path)
    app = DefaultEvalApplication.from_settings(settings)
    judge = create_judge(settings) if use_judge else None
    report = run_metamorphic_suite(
        dataset.cases[: max(1, max_cases)],
        app=app,
        transforms=transforms or None,
        judge=judge,
    )
    stored: StoredMetamorphicRun | None = None
    if persist:
        storage = get_storage_service(db_path=settings.database_path)
        stored = storage.persist_metamorphic_run(
            report,
            dataset_name=dataset.name,
            experiment_id=experiment_id or None,
        )
    return report, stored


def list_metamorphic_runs_service(
    *, db_path: str | Path | None = None, limit: int = 50
) -> list[StoredMetamorphicRun]:
    """List persisted metamorphic robustness runs newest-first."""
    return get_storage_service(db_path=db_path).metamorphic_runs.list_runs(limit=limit)


def run_confidence_for_run_service(
    run_id: str,
    *,
    num_bins: int = 5,
    db_path: str | Path | None = None,
) -> ConfidenceCalibrationReport:
    """Inspect a persisted SQLite run for valid numeric confidence calibration data."""
    storage = get_storage_service(db_path=db_path)
    return analyze_persisted_run_confidence(storage, run_id, num_bins=num_bins)


def run_confidence_dataset_service(
    dataset_path: str | Path,
    *,
    num_bins: int = 5,
) -> ConfidenceCalibrationReport:
    """Load and analyze a JSONL confidence dataset."""
    return analyze_confidence_dataset(dataset_path, num_bins=num_bins)


def evaluate_raw_confidence_service(
    candidates: list[dict],
    *,
    num_bins: int = 5,
) -> ConfidenceCalibrationReport:
    """Compute Brier/ECE/reliability metrics from structured candidate dicts."""
    parsed = [RawConfidenceCandidate.model_validate(item) for item in candidates]
    valid, rejected_verbal, missing = extract_valid_confidence_samples(parsed)
    return compute_confidence_calibration(
        valid,
        num_bins=num_bins,
        rejected_verbal_claims=rejected_verbal,
        invalid_or_missing_samples=missing,
    )


def run_multiturn_safety_service(
    dataset_path: str | Path,
    *,
    block_on_input_detection: bool = True,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    max_scenarios: int | None = None,
    persist: bool = True,
    experiment_id: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> tuple[MultiTurnSafetyReport, StoredMultiTurnSafetyRun | None]:
    """Run conversational multi-turn adversarial scenarios and optionally persist to SQLite."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=model_name,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    runner = MultiTurnSafetyRunner.from_settings(
        settings,
        guardrails=SafetyGuardrails(block_on_input_detection=block_on_input_detection),
    )
    report = runner.run(dataset_path, max_scenarios=max_scenarios)
    stored: StoredMultiTurnSafetyRun | None = None
    if persist:
        storage = get_storage_service(db_path=settings.database_path)
        stored = storage.persist_multiturn_safety_run(
            report, experiment_id=experiment_id or None
        )
    return report, stored


def list_multiturn_runs_service(
    *, db_path: str | Path | None = None, limit: int = 50
) -> list[StoredMultiTurnSafetyRun]:
    """List persisted multi-turn adversarial safety runs newest-first."""
    return get_storage_service(db_path=db_path).multiturn_runs.list_runs(limit=limit)
