"""Backend FastAPI and evaluation workflow services."""

from backend.app.services.evaluation_service import (
    InteractiveEvalReport,
    available_scorers,
    count_dataset_cases,
    run_dataset_evaluation,
    run_interactive_evaluation,
)
from backend.app.services.experiment_service import (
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
from backend.app.services.intelligence_service import (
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
from backend.app.services.job_manager import BackgroundJobManager, JobRecord, job_manager
from backend.app.services.judge_service import (
    evaluate_single_judge,
    get_calibration_notice,
    get_rubric_spec,
    run_judge_calibration_suite,
)
from backend.app.services.openrouter_catalog import (
    DynamicModelMetadata,
    OpenRouterCatalogService,
    openrouter_catalog,
)
from backend.app.services.report_service import (
    export_reports_for_run,
    list_exportable_runs,
    list_stored_reports,
    read_report_content,
)
from backend.app.services.safety_service import (
    get_safety_limitations_notice,
    preview_safety_dataset,
    run_safety_evaluation,
)
from backend.app.services.session_store import (
    SESSION_COOKIE_NAME,
    SessionCredentialStore,
    SessionRecord,
    mask_api_key,
    session_store,
)

__all__ = [
    "BackgroundJobManager",
    "DynamicModelMetadata",
    "InteractiveEvalReport",
    "JobRecord",
    "OpenRouterCatalogService",
    "OverviewMetrics",
    "SESSION_COOKIE_NAME",
    "SessionCredentialStore",
    "SessionRecord",
    "analyze_failures_service",
    "available_scorers",
    "compare_runs_by_id",
    "count_dataset_cases",
    "create_tracked_experiment",
    "evaluate_raw_confidence_service",
    "evaluate_single_judge",
    "export_reports_for_run",
    "get_calibration_notice",
    "get_rubric_spec",
    "get_run_with_results",
    "get_safety_limitations_notice",
    "get_safety_run_with_results",
    "job_manager",
    "list_exportable_runs",
    "list_metamorphic_runs_service",
    "list_multiturn_runs_service",
    "list_stored_reports",
    "list_tracked_experiments",
    "list_tracked_runs",
    "list_tracked_safety_runs",
    "load_overview_metrics",
    "mask_api_key",
    "openrouter_catalog",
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
    "session_store",
    "update_failure_review_service",
]
