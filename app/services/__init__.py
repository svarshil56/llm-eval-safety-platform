"""Thin backend integration services used by the Streamlit dashboard pages."""

from app.services.evaluation_service import (
    InteractiveEvalReport,
    available_scorers,
    count_dataset_cases,
    run_dataset_evaluation,
    run_interactive_evaluation,
)
from app.services.experiment_service import (
    OverviewMetrics,
    compare_runs_by_id,
    create_tracked_experiment,
    get_run_with_results,
    get_safety_run_with_results,
    list_tracked_experiments,
    list_tracked_runs,
    list_tracked_safety_runs,
    load_overview_metrics,
)
from app.services.intelligence_service import (
    analyze_failures_service,
    evaluate_raw_confidence_service,
    list_metamorphic_runs_service,
    list_multiturn_runs_service,
    run_confidence_dataset_service,
    run_confidence_for_run_service,
    run_metamorphic_service,
    run_multiturn_safety_service,
    run_regression_service,
    update_failure_review_service,
)
from app.services.judge_service import (
    evaluate_single_judge,
    get_rubric_spec,
    run_judge_calibration_suite,
)
from app.services.report_service import (
    export_reports_for_run,
    list_exportable_runs,
    list_stored_reports,
    read_report_content,
)
from app.services.safety_service import (
    preview_safety_dataset,
    run_safety_evaluation,
)

__all__ = [
    "InteractiveEvalReport",
    "OverviewMetrics",
    "analyze_failures_service",
    "available_scorers",
    "compare_runs_by_id",
    "count_dataset_cases",
    "create_tracked_experiment",
    "evaluate_raw_confidence_service",
    "evaluate_single_judge",
    "export_reports_for_run",
    "get_rubric_spec",
    "get_run_with_results",
    "get_safety_run_with_results",
    "list_exportable_runs",
    "list_metamorphic_runs_service",
    "list_multiturn_runs_service",
    "list_stored_reports",
    "list_tracked_experiments",
    "list_tracked_runs",
    "list_tracked_safety_runs",
    "load_overview_metrics",
    "preview_safety_dataset",
    "read_report_content",
    "run_confidence_dataset_service",
    "run_confidence_for_run_service",
    "run_dataset_evaluation",
    "run_interactive_evaluation",
    "run_judge_calibration_suite",
    "run_metamorphic_service",
    "run_multiturn_safety_service",
    "run_regression_service",
    "run_safety_evaluation",
    "update_failure_review_service",
]
