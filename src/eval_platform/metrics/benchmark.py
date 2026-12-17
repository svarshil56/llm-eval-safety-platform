"""Benchmark comparison utilities across evaluation runs."""

from __future__ import annotations

from eval_platform.metrics.schemas import (
    BenchmarkComparison,
    BenchmarkDelta,
    MetricsReport,
)


def compare_benchmarks(
    baseline: MetricsReport,
    candidate: MetricsReport,
) -> BenchmarkComparison:
    """Compare two MetricsReport runs, computing metric deltas and fairness warnings."""
    warnings: list[str] = []
    fair_comparison = True

    b_meta = baseline.metadata
    c_meta = candidate.metadata

    if b_meta.dataset_name is None or c_meta.dataset_name is None:
        fair_comparison = False
        warnings.append(
            "Dataset metadata missing on one or both runs; fair comparison cannot be verified."
        )
    elif b_meta.dataset_name != c_meta.dataset_name:
        fair_comparison = False
        warnings.append(
            f"Dataset mismatch: baseline='{b_meta.dataset_name}' vs "
            f"candidate='{c_meta.dataset_name}'."
        )

    if (
        b_meta.dataset_version is not None
        and c_meta.dataset_version is not None
        and b_meta.dataset_version != c_meta.dataset_version
    ):
        fair_comparison = False
        warnings.append(
            f"Dataset version mismatch: baseline='{b_meta.dataset_version}' vs "
            f"candidate='{c_meta.dataset_version}'."
        )

    if baseline.overall.total_examples != candidate.overall.total_examples:
        fair_comparison = False
        warnings.append(
            f"Example count mismatch: baseline={baseline.overall.total_examples} vs "
            f"candidate={candidate.overall.total_examples}."
        )

    b_scorers = set(b_meta.scorers)
    c_scorers = set(c_meta.scorers)
    if b_scorers and c_scorers and b_scorers != c_scorers:
        fair_comparison = False
        warnings.append(
            f"Scorer configuration mismatch: baseline={sorted(b_scorers)} vs "
            f"candidate={sorted(c_scorers)}."
        )

    config_differences: list[str] = []
    for label, b_val, c_val in (
        ("provider", b_meta.provider, c_meta.provider),
        ("model", b_meta.model, c_meta.model),
        ("prompt_version", b_meta.prompt_version, c_meta.prompt_version),
    ):
        if b_val != c_val:
            config_differences.append(
                f"{label}: {b_val or 'unknown'} -> {c_val or 'unknown'}"
            )

    if config_differences:
        warnings.append(
            "Configuration differences detected: " + "; ".join(config_differences) + "."
        )

    if (
        baseline.overall.latency.mean_ms is None
        or candidate.overall.latency.mean_ms is None
    ):
        warnings.append(
            "Latency delta unavailable: one or both runs lack recorded latency measurements."
        )

    b_cls = baseline.overall.classification
    c_cls = candidate.overall.classification

    b_errors = baseline.overall.errored_examples + baseline.overall.skipped_examples
    c_errors = candidate.overall.errored_examples + candidate.overall.skipped_examples

    deltas = BenchmarkDelta(
        total_examples_delta=candidate.overall.total_examples
        - baseline.overall.total_examples,
        error_count_delta=c_errors - b_errors,
        pass_rate_delta=_delta(baseline.overall.pass_rate, candidate.overall.pass_rate),
        accuracy_delta=_delta(b_cls.accuracy, c_cls.accuracy),
        precision_delta=_delta(b_cls.precision, c_cls.precision),
        recall_delta=_delta(b_cls.recall, c_cls.recall),
        f1_delta=_delta(b_cls.f1_score, c_cls.f1_score),
        specificity_delta=_delta(b_cls.specificity, c_cls.specificity),
        mean_latency_ms_delta=_delta(
            baseline.overall.latency.mean_ms, candidate.overall.latency.mean_ms
        ),
    )

    return BenchmarkComparison(
        baseline_metadata=b_meta,
        candidate_metadata=c_meta,
        baseline_metrics=baseline.overall,
        candidate_metrics=candidate.overall,
        deltas=deltas,
        fair_comparison=fair_comparison,
        warnings=warnings,
        details={"config_differences": config_differences},
    )


def _delta(baseline_val: float | None, candidate_val: float | None) -> float | None:
    if baseline_val is None or candidate_val is None:
        return None
    return round(candidate_val - baseline_val, 4)
