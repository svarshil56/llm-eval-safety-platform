"""Service functions connecting the LLM-as-a-Judge page to Phase 6 judge and calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from backend.app.config import build_runtime_settings, get_storage_service
from eval_platform.judge import (
    CALIBRATION_LIMITATIONS_NOTICE,
    DEFAULT_RUBRIC,
    CalibrationReport,
    EnsembleJudge,
    EnsembleJudgeResult,
    EvaluationRubric,
    JudgeBiasReport,
    JudgeFailure,
    JudgeInput,
    JudgeResult,
    MockJudge,
    PairwiseJudgeInput,
    PairwiseJudgeResult,
    create_judge,
    run_calibration,
    run_judge_bias_suite,
)
from eval_platform.storage import StoredRun


def get_rubric_spec() -> EvaluationRubric:
    """Return the canonical three-dimension 1–5 rubric from Phase 6."""
    return DEFAULT_RUBRIC


def get_calibration_notice() -> str:
    """Return the Phase 6 calibration limitations notice."""
    return CALIBRATION_LIMITATIONS_NOTICE


def evaluate_single_judge(
    *,
    question: str,
    answer: str,
    context: str | None = None,
    reference_answer: str | None = None,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    persist: bool = False,
    experiment_id: str | None = None,
    run_name: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> tuple[JudgeResult | JudgeFailure, StoredRun | None]:
    """Run Phase 6 MockJudge or LLMJudge on one question/answer pair."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        judge_model=model_name,
        llm_model=model_name if provider_mode != "openrouter" else None,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    judge_input = JudgeInput(
        question=question,
        answer=answer,
        context=context.strip() if context and context.strip() else None,
        reference_answer=(
            reference_answer.strip() if reference_answer and reference_answer.strip() else None
        ),
    )
    judge = create_judge(settings, model_override=model_name)
    outcome = judge.evaluate(judge_input)

    stored: StoredRun | None = None
    if persist:
        storage = get_storage_service(db_path=settings.database_path)
        stored = storage.persist_judge_evaluation(
            judge_input,
            outcome,
            run_name=run_name.strip() if run_name and run_name.strip() else None,
            experiment_id=experiment_id or None,
        )
    return outcome, stored


def run_judge_calibration_suite(
    dataset_path: str | Path,
    *,
    disagreement_threshold: int = 2,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    persist: bool = False,
    experiment_id: str | None = None,
    run_name: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> tuple[CalibrationReport, StoredRun | None]:
    """Run Phase 6 calibration against human-labelled examples."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        judge_model=model_name,
        llm_model=model_name if provider_mode != "openrouter" else None,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    judge = create_judge(settings, model_override=model_name)
    report = run_calibration(
        dataset_path,
        judge,
        disagreement_threshold=disagreement_threshold,
    )

    stored: StoredRun | None = None
    if persist:
        storage = get_storage_service(db_path=settings.database_path)
        stored = storage.persist_calibration_report(
            report,
            run_name=run_name.strip() if run_name and run_name.strip() else None,
            experiment_id=experiment_id or None,
        )
    return report, stored


def evaluate_pairwise_judge(
    *,
    question: str,
    answer_a: str,
    answer_b: str,
    context: str | None = None,
    reference_answer: str | None = None,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> PairwiseJudgeResult | JudgeFailure:
    """Compare two answers (A vs. B) using MockJudge or configured LLMJudge."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        judge_model=model_name,
        llm_model=model_name if provider_mode != "openrouter" else None,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    judge = create_judge(settings, model_override=model_name)
    return judge.evaluate_pairwise(
        PairwiseJudgeInput(
            question=question,
            answer_a=answer_a,
            answer_b=answer_b,
            context=context.strip() if context and context.strip() else None,
            reference_answer=(
                reference_answer.strip() if reference_answer and reference_answer.strip() else None
            ),
        )
    )


def run_judge_bias_audit_service(
    *,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    judge_family: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> JudgeBiasReport:
    """Run position, verbosity, and self-preference bias checks on a judge."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        judge_model=model_name,
        llm_model=model_name if provider_mode != "openrouter" else None,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    judge = create_judge(settings, model_override=model_name)
    return run_judge_bias_suite(judge, judge_family=judge_family)


def evaluate_ensemble_judge(
    *,
    question: str,
    answer: str,
    context: str | None = None,
    reference_answer: str | None = None,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    judge_models: list[str] | None = None,
    disagreement_threshold: int = 2,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> EnsembleJudgeResult:
    """Score one answer across multiple judges and flag high divergence."""
    cleaned_models = [m.strip() for m in (judge_models or []) if m.strip()]
    judges = []
    if provider_mode == "mock" or not cleaned_models:
        judges = [
            MockJudge(model_name="mock-judge-standard"),
            MockJudge(model_name="mock-judge-strict", strictness_offset=-1),
            MockJudge(model_name="mock-judge-verbose-biased", verbosity_bias_bonus=1),
        ]
    else:
        for slug in cleaned_models:
            settings = build_runtime_settings(
                provider_mode=provider_mode,
                judge_model=slug,
                llm_model=slug if provider_mode != "openrouter" else None,
                db_path=db_path,
                openrouter_api_key=openrouter_api_key,
                llm_api_key=llm_api_key,
            )
            judges.append(create_judge(settings, model_override=slug))
        if len(judges) == 1:
            judges.append(MockJudge(model_name="mock-baseline-judge"))

    ens = EnsembleJudge(judges, disagreement_threshold=disagreement_threshold)
    return ens.evaluate(
        JudgeInput(
            question=question,
            answer=answer,
            context=context.strip() if context and context.strip() else None,
            reference_answer=(
                reference_answer.strip() if reference_answer and reference_answer.strip() else None
            ),
        )
    )
