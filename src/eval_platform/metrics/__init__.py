"""Evaluation metrics, latency analysis, benchmark comparison, and report exports."""

from eval_platform.metrics.aggregation import (
    aggregate_group,
    build_metrics_report,
    records_from_case_results,
    records_from_run_summary,
    summarize_calibration,
)
from eval_platform.metrics.benchmark import compare_benchmarks
from eval_platform.metrics.classification import (
    classification_metrics_from_matrix,
    compute_classification_metrics,
    compute_confusion_matrix,
)
from eval_platform.metrics.latency import compute_latency_stats
from eval_platform.metrics.reports import (
    MetricsInputError,
    export_comparison_reports,
    export_metrics_reports,
    load_calibration_report,
    load_metrics_input,
    render_comparison_markdown,
    render_metrics_markdown,
)
from eval_platform.metrics.schemas import (
    BenchmarkComparison,
    BenchmarkDelta,
    CalibrationMetricsSummary,
    ClassificationMetrics,
    ConfusionMatrix,
    DimensionCalibrationMetrics,
    EvaluationRecord,
    GroupMetrics,
    LatencyStats,
    MetricsReport,
    RecordOutcomeStatus,
    RunMetadata,
)

__all__ = [
    "BenchmarkComparison",
    "BenchmarkDelta",
    "CalibrationMetricsSummary",
    "ClassificationMetrics",
    "ConfusionMatrix",
    "DimensionCalibrationMetrics",
    "EvaluationRecord",
    "GroupMetrics",
    "LatencyStats",
    "MetricsInputError",
    "MetricsReport",
    "RecordOutcomeStatus",
    "RunMetadata",
    "aggregate_group",
    "build_metrics_report",
    "classification_metrics_from_matrix",
    "compare_benchmarks",
    "compute_classification_metrics",
    "compute_confusion_matrix",
    "compute_latency_stats",
    "export_comparison_reports",
    "export_metrics_reports",
    "load_calibration_report",
    "load_metrics_input",
    "records_from_case_results",
    "records_from_run_summary",
    "render_comparison_markdown",
    "render_metrics_markdown",
    "summarize_calibration",
]
