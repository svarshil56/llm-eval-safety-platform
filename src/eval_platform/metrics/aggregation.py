"""Aggregate deterministic evaluation records and Phase 6 calibration results."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from eval_platform.evaluation.schemas import CaseResult, EvaluationRunSummary
from eval_platform.judge.schemas import CalibrationReport
from eval_platform.metrics.classification import compute_classification_metrics
from eval_platform.metrics.latency import compute_latency_stats
from eval_platform.metrics.statistics import (
    compute_accuracy_ci,
    compute_f1_ci,
    compute_pass_rate_ci,
)
from eval_platform.metrics.schemas import (
    CalibrationMetricsSummary,
    DimensionCalibrationMetrics,
    EvaluationRecord,
    GroupMetrics,
    MetricsReport,
    RecordOutcomeStatus,
    RunMetadata,
)


def records_from_run_summary(
    summary: EvaluationRunSummary,
    *,
    ground_truth_map: Mapping[str, bool | None] | None = None,
) -> list[EvaluationRecord]:
    """Convert a Phase 5 EvaluationRunSummary into normalized EvaluationRecords."""
    return records_from_case_results(
        summary.results,
        dataset_name=summary.dataset_name,
        dataset_version=summary.dataset_version,
        ground_truth_map=ground_truth_map,
    )


def records_from_case_results(
    results: Sequence[CaseResult],
    *,
    dataset_name: str | None = None,
    dataset_version: str | None = None,
    ground_truth_map: Mapping[str, bool | None] | None = None,
) -> list[EvaluationRecord]:
    """Convert Phase 5 CaseResult objects into normalized EvaluationRecords."""
    records: list[EvaluationRecord] = []
    for res in results:
        expected_passed = res.ground_truth_label
        if expected_passed is None and ground_truth_map is not None:
            expected_passed = ground_truth_map.get(res.test_case_id)

        records.append(
            EvaluationRecord(
                run_id=res.run_id,
                test_case_id=res.test_case_id,
                dataset_name=dataset_name,
                dataset_version=dataset_version,
                category=res.category,
                scorer_name=res.scorer_name,
                status=RecordOutcomeStatus(res.status.value),
                predicted_passed=res.passed
                if res.status.value == "completed"
                else None,
                expected_passed=expected_passed,
                score=res.score if res.status.value == "completed" else None,
                latency_ms=res.latency_ms,
                provider=res.provider,
                model=res.model,
                prompt_version=res.prompt_version,
            )
        )
    return records


def aggregate_group(
    group_name: str,
    records: Sequence[EvaluationRecord],
) -> GroupMetrics:
    """Compute pass rate, classification metrics, and latency stats for a record group."""
    total_examples = len(records)
    completed: list[EvaluationRecord] = []
    errored_examples = 0
    skipped_examples = 0

    for record in records:
        if record.status == RecordOutcomeStatus.COMPLETED:
            completed.append(record)
        elif record.status == RecordOutcomeStatus.SKIPPED:
            skipped_examples += 1
        else:
            errored_examples += 1

    passed_examples = sum(1 for r in completed if r.predicted_passed is True)
    failed_examples = sum(1 for r in completed if r.predicted_passed is False)

    expected_outcomes: list[bool] = []
    predicted_outcomes: list[bool] = []
    unlabeled_completed = 0

    for r in completed:
        if r.expected_passed is not None and r.predicted_passed is not None:
            expected_outcomes.append(r.expected_passed)
            predicted_outcomes.append(r.predicted_passed)
        else:
            unlabeled_completed += 1

    excluded_from_classification = (
        errored_examples + skipped_examples + unlabeled_completed
    )

    completed_with_outcome = passed_examples + failed_examples
    pass_rate: float | None = (
        round(passed_examples / completed_with_outcome, 4)
        if completed_with_outcome > 0
        else None
    )

    scores = [r.score for r in completed if r.score is not None]
    average_score: float | None = (
        round(sum(scores) / len(scores), 4) if scores else None
    )

    classification = compute_classification_metrics(
        expected_outcomes, predicted_outcomes
    )
    completed_bools = [
        r.predicted_passed
        for r in completed
        if r.predicted_passed is not None
    ]
    pass_rate_ci = compute_pass_rate_ci(completed_bools)
    accuracy_ci = compute_accuracy_ci(expected_outcomes, predicted_outcomes)
    f1_ci = compute_f1_ci(expected_outcomes, predicted_outcomes)
    latency = compute_latency_stats([r.latency_ms for r in records])

    return GroupMetrics(
        group_name=group_name,
        total_examples=total_examples,
        completed_examples=len(completed),
        passed_examples=passed_examples,
        failed_examples=failed_examples,
        errored_examples=errored_examples,
        skipped_examples=skipped_examples,
        excluded_from_classification=excluded_from_classification,
        unlabeled_completed_examples=unlabeled_completed,
        pass_rate=pass_rate,
        pass_rate_ci=pass_rate_ci,
        accuracy_ci=accuracy_ci,
        f1_ci=f1_ci,
        average_score=average_score,
        classification=classification,
        latency=latency,
    )


def summarize_calibration(report: CalibrationReport) -> CalibrationMetricsSummary:
    """Compute dimension-wise MAE and exact/within-1 agreement from a CalibrationReport."""
    ok_items = [item for item in report.items if item.status == "ok"]

    if ok_items:
        rel_dim = _dimension_stats_from_items(
            "relevance",
            [item.relevance_abs_error for item in ok_items],
            [item.relevance_exact_match for item in ok_items],
            total_evaluated=len(ok_items),
        )
        grd_comparable = [item for item in ok_items if item.groundedness_comparable]
        grd_dim = _dimension_stats_from_items(
            "groundedness",
            [item.groundedness_abs_error for item in grd_comparable],
            [item.groundedness_exact_match for item in grd_comparable],
            total_evaluated=len(ok_items),
        )
        cmp_dim = _dimension_stats_from_items(
            "completeness",
            [item.completeness_abs_error for item in ok_items],
            [item.completeness_exact_match for item in ok_items],
            total_evaluated=len(ok_items),
        )
    else:
        eval_count = report.evaluated_examples
        grd_count = report.groundedness_comparable_count
        rel_dim = DimensionCalibrationMetrics(
            dimension="relevance",
            comparable_count=eval_count,
            not_applicable_count=0,
            mae=report.relevance_mae,
            exact_agreements=report.relevance_exact_agreements,
            exact_agreement_rate=round(report.relevance_exact_agreements / eval_count, 4)
            if eval_count > 0
            else None,
        )
        grd_dim = DimensionCalibrationMetrics(
            dimension="groundedness",
            comparable_count=grd_count,
            not_applicable_count=max(0, eval_count - grd_count),
            mae=report.groundedness_mae,
            exact_agreements=report.groundedness_exact_agreements,
            exact_agreement_rate=round(report.groundedness_exact_agreements / grd_count, 4)
            if grd_count > 0
            else None,
        )
        cmp_dim = DimensionCalibrationMetrics(
            dimension="completeness",
            comparable_count=eval_count,
            not_applicable_count=0,
            mae=report.completeness_mae,
            exact_agreements=report.completeness_exact_agreements,
            exact_agreement_rate=round(report.completeness_exact_agreements / eval_count, 4)
            if eval_count > 0
            else None,
        )

    rel_dim = rel_dim.model_copy(
        update={
            "cohens_kappa": report.relevance_cohens_kappa,
            "spearman_correlation": report.relevance_spearman,
        }
    )
    grd_dim = grd_dim.model_copy(
        update={
            "cohens_kappa": report.groundedness_cohens_kappa,
            "spearman_correlation": report.groundedness_spearman,
        }
    )
    cmp_dim = cmp_dim.model_copy(
        update={
            "cohens_kappa": report.completeness_cohens_kappa,
            "spearman_correlation": report.completeness_spearman,
        }
    )

    total_dim_comparisons = (
        rel_dim.comparable_count + grd_dim.comparable_count + cmp_dim.comparable_count
    )
    total_exact_agreements = (
        rel_dim.exact_agreements + grd_dim.exact_agreements + cmp_dim.exact_agreements
    )
    overall_exact_rate = (
        round(total_exact_agreements / total_dim_comparisons, 4)
        if total_dim_comparisons > 0
        else None
    )

    return CalibrationMetricsSummary(
        dataset_path=report.dataset_path,
        judge_model=report.judge_model,
        evaluation_method=report.evaluation_method.value,
        total_examples=report.total_examples,
        evaluated_examples=report.evaluated_examples,
        failed_examples=report.failed_examples,
        comparable_groundedness_examples=grd_dim.comparable_count,
        not_applicable_groundedness_examples=grd_dim.not_applicable_count,
        overall_exact_agreement_rate=overall_exact_rate,
        significant_disagreement_count=len(report.significant_disagreement_ids),
        dimensions={
            "relevance": rel_dim,
            "groundedness": grd_dim,
            "completeness": cmp_dim,
        },
    )


def build_metrics_report(
    records: Sequence[EvaluationRecord],
    *,
    metadata: RunMetadata | None = None,
    calibration: CalibrationReport | None = None,
) -> MetricsReport:
    """Aggregate records into overall, per-scorer, and per-dataset metrics with warnings."""
    overall = aggregate_group("overall", records)

    scorer_buckets: dict[str, list[EvaluationRecord]] = defaultdict(list)
    dataset_buckets: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for record in records:
        scorer_buckets[record.scorer_name or "unknown"].append(record)
        dataset_buckets[record.dataset_name or "unknown"].append(record)

    by_scorer = {
        key: aggregate_group(key, scorer_buckets[key])
        for key in sorted(scorer_buckets)
    }
    by_dataset = {
        key: aggregate_group(key, dataset_buckets[key])
        for key in sorted(dataset_buckets)
    }

    resolved_metadata = metadata or _infer_metadata(records)
    if not resolved_metadata.scorers:
        resolved_metadata.scorers = sorted(
            name for name in scorer_buckets if name != "unknown"
        )

    warnings: list[str] = []
    if overall.total_examples == 0:
        warnings.append("No evaluation records were provided.")
    if overall.errored_examples > 0 or overall.skipped_examples > 0:
        warnings.append(
            f"Excluded {overall.errored_examples} errored and {overall.skipped_examples} "
            "skipped records from pass rate and confusion matrix calculations."
        )
    if overall.unlabeled_completed_examples > 0:
        warnings.append(
            f"Excluded {overall.unlabeled_completed_examples} completed records without "
            "ground-truth labels from the confusion matrix."
        )
    for reason in overall.classification.undefined_reasons:
        warnings.append(reason)
    if overall.latency.sample_count == 0:
        warnings.append("Latency metrics unavailable: no latency values were recorded.")
    elif overall.latency.missing_count > 0:
        warnings.append(
            f"{overall.latency.missing_count} record(s) lacked latency measurements and "
            "were excluded from latency statistics."
        )

    cal_summary = summarize_calibration(calibration) if calibration is not None else None
    if cal_summary is not None and cal_summary.evaluated_examples == 0:
        warnings.append("Judge calibration report contains 0 evaluated examples.")

    return MetricsReport(
        metadata=resolved_metadata,
        overall=overall,
        by_scorer=by_scorer,
        by_dataset=by_dataset,
        calibration=cal_summary,
        warnings=warnings,
    )


def _dimension_stats_from_items(
    dimension: str,
    abs_errors: Sequence[int | None],
    exact_matches: Sequence[bool | None],
    *,
    total_evaluated: int,
) -> DimensionCalibrationMetrics:
    valid_errors = [err for err in abs_errors if err is not None]
    comparable_count = len(valid_errors)
    not_applicable_count = max(0, total_evaluated - comparable_count)

    if comparable_count == 0:
        return DimensionCalibrationMetrics(
            dimension=dimension,
            comparable_count=0,
            not_applicable_count=not_applicable_count,
            mae=None,
            exact_agreements=0,
            exact_agreement_rate=None,
            within_one_agreements=0,
            within_one_agreement_rate=None,
        )

    exact_agreements = sum(1 for match in exact_matches if match is True)
    within_one = sum(1 for err in valid_errors if err <= 1)

    return DimensionCalibrationMetrics(
        dimension=dimension,
        comparable_count=comparable_count,
        not_applicable_count=not_applicable_count,
        mae=round(sum(valid_errors) / comparable_count, 4),
        exact_agreements=exact_agreements,
        exact_agreement_rate=round(exact_agreements / comparable_count, 4),
        within_one_agreements=within_one,
        within_one_agreement_rate=round(within_one / comparable_count, 4),
    )


def _infer_metadata(records: Sequence[EvaluationRecord]) -> RunMetadata:
    return RunMetadata(
        run_id=_single_or_none(r.run_id for r in records),
        dataset_name=_single_or_none(r.dataset_name for r in records),
        dataset_version=_single_or_none(r.dataset_version for r in records),
        provider=_single_or_none(r.provider for r in records),
        model=_single_or_none(r.model for r in records),
        prompt_version=_single_or_none(r.prompt_version for r in records),
        scorers=sorted({r.scorer_name for r in records if r.scorer_name}),
    )


def _single_or_none(values) -> str | None:
    unique = {val for val in values if val}
    if len(unique) == 1:
        return next(iter(unique))
    return None
