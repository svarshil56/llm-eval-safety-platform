"""Calibration dataset loader and human-vs-judge agreement analysis."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from eval_platform.judge.agreement import cohens_kappa, spearman_correlation
from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.schemas import (
    CalibrationExample,
    CalibrationItemResult,
    CalibrationReport,
    GroundednessStatus,
    JudgeFailure,
)

CALIBRATION_LIMITATIONS_NOTICE = (
    "Calibration examples are synthetic, illustrative manually prepared annotations, "
    "not independently verified expert labels. Even with 100+ synthetic rows, agreement "
    "metrics only validate rubric alignment on this synthetic distribution; LLM-as-a-Judge "
    "can still exhibit verbosity, position, or self-preference bias, so human review remains essential."
)


class CalibrationDatasetError(ValueError):
    """Raised when a calibration JSONL file cannot be loaded or fails validation."""


def load_calibration_dataset(path: str | Path) -> list[CalibrationExample]:
    """Load and validate human-labelled judge calibration examples from JSONL."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Calibration dataset not found: {file_path}")
    if not file_path.is_file():
        raise CalibrationDatasetError(f"Calibration dataset path is not a file: {file_path}")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CalibrationDatasetError(f"Unable to read {file_path}: {exc}") from exc

    examples: list[CalibrationExample] = []
    seen_ids: dict[str, int] = {}
    errors: list[str] = []

    for line_num, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_num}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(parsed, dict):
            errors.append(f"Line {line_num}: expected JSON object")
            continue

        try:
            example = CalibrationExample.model_validate(parsed)
        except ValidationError as exc:
            errors.append(f"Line {line_num}: {exc}")
            continue

        if example.id in seen_ids:
            errors.append(
                f"Line {line_num}: duplicate id '{example.id}' (first seen at line {seen_ids[example.id]})"
            )
            continue

        seen_ids[example.id] = line_num
        examples.append(example)

    if errors:
        joined = "\n  - ".join(errors)
        raise CalibrationDatasetError(
            f"Calibration dataset validation failed for {file_path}:\n  - {joined}"
        )
    if not examples:
        raise CalibrationDatasetError(f"Calibration dataset is empty: {file_path}")

    return examples


def run_calibration(
    dataset_or_examples: str | Path | Sequence[CalibrationExample],
    judge: MockJudge | LLMJudge,
    *,
    disagreement_threshold: int = 2,
) -> CalibrationReport:
    """Compare judge scores against human-labelled examples and compute MAE/agreements."""
    if disagreement_threshold < 1:
        raise ValueError("disagreement_threshold must be >= 1")

    if isinstance(dataset_or_examples, (str, Path)):
        dataset_label = str(dataset_or_examples)
        examples = load_calibration_dataset(dataset_or_examples)
    else:
        dataset_label = "<in-memory>"
        examples = list(dataset_or_examples)
        if not examples:
            raise CalibrationDatasetError("Calibration examples must not be empty.")

    items: list[CalibrationItemResult] = []
    rel_errors: list[int] = []
    grd_errors: list[int] = []
    cmp_errors: list[int] = []
    rel_exact = 0
    grd_exact = 0
    cmp_exact = 0
    significant_ids: list[str] = []
    failed_count = 0

    for example in examples:
        outcome = judge.evaluate(example.to_judge_input())
        if isinstance(outcome, JudgeFailure):
            failed_count += 1
            items.append(
                CalibrationItemResult(
                    id=example.id,
                    question=example.question,
                    status="error",
                    human_relevance_score=example.human_relevance_score,
                    human_groundedness_score=example.human_groundedness_score,
                    groundedness_comparable=False,
                    human_completeness_score=example.human_completeness_score,
                    human_rationale=example.human_rationale,
                    error=f"{outcome.error_category}: {outcome.error_message}",
                )
            )
            continue

        rel_err = abs(outcome.relevance_score - example.human_relevance_score)
        cmp_err = abs(outcome.completeness_score - example.human_completeness_score)
        rel_match = rel_err == 0
        cmp_match = cmp_err == 0

        rel_errors.append(rel_err)
        cmp_errors.append(cmp_err)
        if rel_match:
            rel_exact += 1
        if cmp_match:
            cmp_exact += 1

        groundedness_comparable = (
            example.groundedness_status == GroundednessStatus.APPLICABLE
            and example.human_groundedness_score is not None
            and outcome.groundedness_status == GroundednessStatus.APPLICABLE
            and outcome.groundedness_score is not None
        )
        grd_err: int | None = None
        grd_match: bool | None = None
        comparable_errors = [rel_err, cmp_err]

        if groundedness_comparable:
            assert example.human_groundedness_score is not None
            assert outcome.groundedness_score is not None
            grd_err = abs(outcome.groundedness_score - example.human_groundedness_score)
            grd_match = grd_err == 0
            grd_errors.append(grd_err)
            comparable_errors.append(grd_err)
            if grd_match:
                grd_exact += 1

        max_err = max(comparable_errors)
        significant = max_err >= disagreement_threshold
        if significant:
            significant_ids.append(example.id)

        items.append(
            CalibrationItemResult(
                id=example.id,
                question=example.question,
                status="ok",
                human_relevance_score=example.human_relevance_score,
                judge_relevance_score=outcome.relevance_score,
                relevance_abs_error=rel_err,
                relevance_exact_match=rel_match,
                human_groundedness_score=example.human_groundedness_score,
                judge_groundedness_score=outcome.groundedness_score,
                groundedness_comparable=groundedness_comparable,
                groundedness_abs_error=grd_err,
                groundedness_exact_match=grd_match,
                human_completeness_score=example.human_completeness_score,
                judge_completeness_score=outcome.completeness_score,
                completeness_abs_error=cmp_err,
                completeness_exact_match=cmp_match,
                max_abs_error=max_err,
                has_significant_disagreement=significant,
                human_rationale=example.human_rationale,
                judge_summary=outcome.overall_summary,
            )
        )

    evaluated_count = len(examples) - failed_count
    rel_human = [it.human_relevance_score for it in items if it.status == "ok" and it.judge_relevance_score is not None]
    rel_judge = [it.judge_relevance_score for it in items if it.status == "ok" and it.judge_relevance_score is not None]
    grd_human = [it.human_groundedness_score for it in items if it.status == "ok" and it.groundedness_comparable and it.human_groundedness_score is not None and it.judge_groundedness_score is not None]
    grd_judge = [it.judge_groundedness_score for it in items if it.status == "ok" and it.groundedness_comparable and it.human_groundedness_score is not None and it.judge_groundedness_score is not None]
    cmp_human = [it.human_completeness_score for it in items if it.status == "ok" and it.judge_completeness_score is not None]
    cmp_judge = [it.judge_completeness_score for it in items if it.status == "ok" and it.judge_completeness_score is not None]

    rubric_labels = (1, 2, 3, 4, 5)
    return CalibrationReport(
        dataset_path=dataset_label,
        evaluation_method=judge.evaluation_method,
        judge_model=judge.model_name,
        disagreement_threshold=disagreement_threshold,
        total_examples=len(examples),
        evaluated_examples=evaluated_count,
        failed_examples=failed_count,
        relevance_mae=_mean_or_none(rel_errors),
        groundedness_mae=_mean_or_none(grd_errors),
        groundedness_comparable_count=len(grd_errors),
        completeness_mae=_mean_or_none(cmp_errors),
        relevance_exact_agreements=rel_exact,
        groundedness_exact_agreements=grd_exact,
        completeness_exact_agreements=cmp_exact,
        relevance_cohens_kappa=cohens_kappa(rel_human, rel_judge, labels=rubric_labels),
        groundedness_cohens_kappa=cohens_kappa(grd_human, grd_judge, labels=rubric_labels),
        completeness_cohens_kappa=cohens_kappa(cmp_human, cmp_judge, labels=rubric_labels),
        relevance_spearman=spearman_correlation(rel_human, rel_judge),
        groundedness_spearman=spearman_correlation(grd_human, grd_judge),
        completeness_spearman=spearman_correlation(cmp_human, cmp_judge),
        significant_disagreement_ids=significant_ids,
        limitations_notice=CALIBRATION_LIMITATIONS_NOTICE,
        items=items,
    )


def _mean_or_none(values: list[int]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)
