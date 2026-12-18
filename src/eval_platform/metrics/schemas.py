"""Pydantic schemas for classification metrics, aggregation, latency, benchmarks, and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.metrics.statistics import ConfidenceInterval


class RecordOutcomeStatus(str, Enum):
    """Normalized execution status for an evaluation record."""

    COMPLETED = "completed"
    EXECUTION_ERROR = "execution_error"
    SCORING_ERROR = "scoring_error"
    SKIPPED = "skipped"


class EvaluationRecord(BaseModel):
    """Normalized input record consumed by the metrics aggregation engine."""

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    test_case_id: str
    dataset_name: str | None = None
    dataset_version: str | None = None
    category: str | None = None
    scorer_name: str | None = None
    status: RecordOutcomeStatus = RecordOutcomeStatus.COMPLETED
    predicted_passed: bool | None = None
    expected_passed: bool | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None


class ConfusionMatrix(BaseModel):
    """Binary confusion matrix where positive = expected PASS and negative = expected FAIL."""

    model_config = ConfigDict(extra="forbid")

    positive_label: str = "PASS (expected_passed=True)"
    negative_label: str = "FAIL (expected_passed=False)"
    tp: int = Field(default=0, ge=0)
    tn: int = Field(default=0, ge=0)
    fp: int = Field(default=0, ge=0)
    fn: int = Field(default=0, ge=0)

    @property
    def total(self) -> int:
        """Total labeled completed records included in the confusion matrix."""
        return self.tp + self.tn + self.fp + self.fn


class ClassificationMetrics(BaseModel):
    """Binary classification metrics derived from a ConfusionMatrix."""

    model_config = ConfigDict(extra="forbid")

    confusion_matrix: ConfusionMatrix
    labeled_examples: int = Field(ge=0)
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    f1_score: float | None = Field(default=None, ge=0.0, le=1.0)
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    specificity: float | None = Field(default=None, ge=0.0, le=1.0)
    undefined_reasons: list[str] = Field(default_factory=list)


class LatencyStats(BaseModel):
    """Latency summary computed strictly from recorded non-missing measurements."""

    model_config = ConfigDict(extra="forbid")

    sample_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    min_ms: float | None = Field(default=None, ge=0.0)
    max_ms: float | None = Field(default=None, ge=0.0)
    mean_ms: float | None = Field(default=None, ge=0.0)
    median_ms: float | None = Field(default=None, ge=0.0)
    p95_ms: float | None = Field(default=None, ge=0.0)
    note: str = (
        "Measured from recorded test run latencies only; does not represent production SLAs."
    )


class GroupMetrics(BaseModel):
    """Aggregated evaluation metrics for an overall run or a single group (scorer/dataset)."""

    model_config = ConfigDict(extra="forbid")

    group_name: str
    total_examples: int = Field(ge=0)
    completed_examples: int = Field(ge=0)
    passed_examples: int = Field(ge=0)
    failed_examples: int = Field(ge=0)
    errored_examples: int = Field(ge=0)
    skipped_examples: int = Field(ge=0)
    excluded_from_classification: int = Field(ge=0)
    unlabeled_completed_examples: int = Field(ge=0)
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    pass_rate_ci: ConfidenceInterval | None = None
    accuracy_ci: ConfidenceInterval | None = None
    f1_ci: ConfidenceInterval | None = None
    average_score: float | None = Field(default=None, ge=0.0, le=1.0)
    classification: ClassificationMetrics
    latency: LatencyStats


class DimensionCalibrationMetrics(BaseModel):
    """Dimension-level agreement and error statistics between judge and human labels."""

    model_config = ConfigDict(extra="forbid")

    dimension: str
    comparable_count: int = Field(ge=0)
    not_applicable_count: int = Field(ge=0)
    mae: float | None = Field(default=None, ge=0.0)
    exact_agreements: int = Field(ge=0)
    exact_agreement_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    within_one_agreements: int | None = Field(default=None, ge=0)
    within_one_agreement_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    cohens_kappa: float | None = Field(default=None, ge=-1.0, le=1.0)
    spearman_correlation: float | None = Field(default=None, ge=-1.0, le=1.0)


class CalibrationMetricsSummary(BaseModel):
    """Judge calibration summary kept separate from deterministic classification metrics."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str
    judge_model: str
    evaluation_method: str
    total_examples: int = Field(ge=0)
    evaluated_examples: int = Field(ge=0)
    failed_examples: int = Field(ge=0)
    comparable_groundedness_examples: int = Field(ge=0)
    not_applicable_groundedness_examples: int = Field(ge=0)
    overall_exact_agreement_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    significant_disagreement_count: int = Field(ge=0)
    dimensions: dict[str, DimensionCalibrationMetrics] = Field(default_factory=dict)
    note: str = (
        "Judge-human agreement is not deterministic classification accuracy and is "
        "kept separate from deterministic scorer metrics."
    )


class RunMetadata(BaseModel):
    """Observed metadata for a benchmarked evaluation run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    dataset_name: str | None = None
    dataset_version: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    scorers: list[str] = Field(default_factory=list)
    source_path: str | None = None


class MetricsReport(BaseModel):
    """Complete aggregate metrics report ready for JSON, CSV, and Markdown export."""

    model_config = ConfigDict(extra="forbid")

    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: RunMetadata
    overall: GroupMetrics
    by_scorer: dict[str, GroupMetrics] = Field(default_factory=dict)
    by_dataset: dict[str, GroupMetrics] = Field(default_factory=dict)
    calibration: CalibrationMetricsSummary | None = None
    warnings: list[str] = Field(default_factory=list)


class BenchmarkDelta(BaseModel):
    """Signed numeric differences (candidate minus baseline) for comparable metrics."""

    model_config = ConfigDict(extra="forbid")

    total_examples_delta: int
    error_count_delta: int
    pass_rate_delta: float | None = None
    accuracy_delta: float | None = None
    precision_delta: float | None = None
    recall_delta: float | None = None
    f1_delta: float | None = None
    specificity_delta: float | None = None
    mean_latency_ms_delta: float | None = None


class BenchmarkComparison(BaseModel):
    """Side-by-side comparison of baseline and candidate evaluation runs."""

    model_config = ConfigDict(extra="forbid")

    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    baseline_metadata: RunMetadata
    candidate_metadata: RunMetadata
    baseline_metrics: GroupMetrics
    candidate_metrics: GroupMetrics
    deltas: BenchmarkDelta
    fair_comparison: bool
    warnings: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
