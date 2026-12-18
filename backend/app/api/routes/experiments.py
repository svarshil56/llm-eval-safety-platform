"""Dashboard summary, experiments, run history, comparisons, and intelligence routes."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.services import (
    analyze_failures_service,
    compare_runs_by_id,
    create_tracked_experiment,
    get_run_with_results,
    get_safety_run_with_results,
    list_exportable_runs,
    list_metamorphic_runs_service,
    list_tracked_experiments,
    list_tracked_runs,
    list_tracked_safety_runs,
    load_overview_metrics,
    run_confidence_dataset_service,
    run_confidence_for_run_service,
    run_metamorphic_service,
    run_regression_service,
    update_failure_review_service,
)
from backend.app.api.routes.datasets import resolve_dataset_path
from backend.app.schemas import (
    CompareRunsRequest,
    ExperimentCreateRequest,
    FailureReviewRequest,
    MetamorphicRunRequest,
)
from eval_platform.intelligence import FailureCategory, ReviewStatus
from eval_platform.storage import RecordNotFoundError, RunStatus

router = APIRouter(prefix="/api", tags=["experiments-runs-intelligence"])


@router.get("/dashboard/summary")
def get_dashboard_summary(db_path: str | None = Query(default=None)):
    """Aggregate real overview KPIs, quality trends, and safety posture from SQLite."""
    return load_overview_metrics(db_path=db_path).model_dump(mode="json")


@router.get("/experiments")
def get_experiments(
    limit: int = Query(default=100, ge=1, le=500),
    db_path: str | None = Query(default=None),
):
    """List tracked experiment configurations."""
    items = list_tracked_experiments(limit=limit, db_path=db_path)
    return {"experiments": [e.model_dump(mode="json") for e in items]}


@router.post("/experiments", status_code=201)
def create_experiment(
    payload: ExperimentCreateRequest, db_path: str | None = Query(default=None)
):
    """Create a repeatable experiment record."""
    created = create_tracked_experiment(
        name=payload.name,
        description=payload.description,
        dataset_name=payload.dataset_name or None,
        provider=payload.provider or None,
        model=payload.model or None,
        prompt_version=payload.prompt_version or None,
        scorers=payload.scorers,
        db_path=db_path,
    )
    return {"experiment": created.model_dump(mode="json")}


@router.get("/runs")
def list_runs(
    kind: Literal["all", "evaluation", "safety"] = Query(default="all"),
    dataset: str | None = Query(default=None),
    model: str | None = Query(default=None),
    provider: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db_path: str | None = Query(default=None),
):
    """List persisted evaluation and safety runs with optional filters."""
    eval_runs: list[dict] = []
    safety_runs: list[dict] = []

    status_enum: RunStatus | None = None
    if status and status.strip():
        try:
            status_enum = RunStatus(status.strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid status filter '{status}'."
            ) from exc

    if kind in {"all", "evaluation"}:
        runs = list_tracked_runs(
            dataset_name=dataset or None,
            model=model or None,
            provider=provider or None,
            status=status_enum,
            limit=limit,
            db_path=db_path,
        )
        eval_runs = [r.model_dump(mode="json") for r in runs]

    if kind in {"all", "safety"}:
        sruns = list_tracked_safety_runs(
            dataset_name=dataset or None,
            model=model or None,
            provider=provider or None,
            limit=limit,
            db_path=db_path,
        )
        safety_runs = [s.model_dump(mode="json") for s in sruns]

    exportable = [
        {"run_id": rid, "label": label}
        for rid, label in list_exportable_runs(db_path=db_path)
    ]

    return {
        "evaluation_runs": eval_runs,
        "safety_runs": safety_runs,
        "exportable_options": exportable,
    }


@router.get("/runs/{run_id}")
def get_run_detail(run_id: str, db_path: str | None = Query(default=None)):
    """Fetch any persisted evaluation or safety run alongside per-case details."""
    try:
        run_obj, eval_results = get_run_with_results(run_id, db_path=db_path)
        return {
            "kind": "evaluation",
            "run": run_obj.model_dump(mode="json"),
            "results": [r.model_dump(mode="json") for r in eval_results],
        }
    except RecordNotFoundError:
        srun, safety_results = get_safety_run_with_results(run_id, db_path=db_path)
        return {
            "kind": "safety",
            "run": srun.model_dump(mode="json"),
            "results": [r.model_dump(mode="json") for r in safety_results],
        }


@router.post("/compare")
def compare_runs(payload: CompareRunsRequest, db_path: str | None = Query(default=None)):
    """Compare baseline and candidate runs with compatibility checks and optional regression gate."""
    comparison = compare_runs_by_id(
        payload.baseline_run_id,
        payload.candidate_run_id,
        db_path=db_path,
    )
    regression = None
    if payload.include_regression_gate:
        regression = run_regression_service(
            payload.baseline_run_id,
            payload.candidate_run_id,
            max_pass_rate_drop=payload.max_pass_rate_drop,
            max_new_failures=payload.max_new_failures,
            max_judge_score_drop=payload.max_judge_score_drop,
            max_asr_increase=payload.max_asr_increase,
            db_path=db_path,
        )
    return {
        "comparison": comparison.model_dump(mode="json"),
        "regression": regression.model_dump(mode="json") if regression else None,
    }


@router.get("/intelligence/failures")
def get_failure_analysis(
    run_id: str | None = Query(default=None),
    use_judge: bool = Query(default=False),
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = Query(default="mock"),
    judge_model_name: str | None = Query(default=None),
    db_path: str | None = Query(default=None),
):
    """Classify and group observed failures across persisted evaluation runs."""
    run_ids = [run_id] if run_id and run_id.strip() else None
    report = analyze_failures_service(
        run_ids=run_ids,
        use_judge=use_judge,
        provider_mode=provider_mode,
        judge_model_name=judge_model_name,
        db_path=db_path,
    )
    return report.model_dump(mode="json")


@router.post("/intelligence/failures/review")
def submit_failure_review(
    payload: FailureReviewRequest, db_path: str | None = Query(default=None)
):
    """Save a manual failure taxonomy review state and notes."""
    try:
        status_enum = ReviewStatus(payload.review_status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid review_status: {exc}") from exc

    cat_enum: FailureCategory | None = None
    if payload.reviewed_category and payload.reviewed_category.strip():
        try:
            cat_enum = FailureCategory(payload.reviewed_category.strip())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid reviewed_category: {exc}") from exc

    record = update_failure_review_service(
        run_id=payload.run_id,
        test_case_id=payload.test_case_id,
        review_status=status_enum,
        reviewed_category=cat_enum,
        reviewer_notes=payload.reviewer_notes,
        db_path=db_path,
    )
    return {"review": record.model_dump(mode="json")}


@router.post("/intelligence/metamorphic")
def run_metamorphic(
    payload: MetamorphicRunRequest, db_path: str | None = Query(default=None)
):
    """Run metamorphic robustness perturbations with optional judge entailment."""
    ds_path = resolve_dataset_path(payload.dataset_name)
    report, stored = run_metamorphic_service(
        ds_path,
        max_cases=payload.max_cases,
        provider_mode=payload.provider_mode,
        model_name=payload.model_name,
        use_judge=payload.use_judge,
        persist=payload.persist,
        experiment_id=payload.experiment_id,
        db_path=db_path,
    )
    return {
        "report": report.model_dump(mode="json"),
        "stored_run": stored.model_dump(mode="json") if stored else None,
    }


@router.get("/intelligence/metamorphic")
def list_metamorphic_runs(
    limit: int = Query(default=50, ge=1, le=200),
    db_path: str | None = Query(default=None),
):
    """List persisted metamorphic robustness runs."""
    runs = list_metamorphic_runs_service(limit=limit, db_path=db_path)
    return {"runs": [r.model_dump(mode="json") for r in runs]}


@router.get("/intelligence/confidence")
def get_confidence_calibration(
    run_id: str | None = Query(default=None),
    dataset_name: str = Query(default="confidence_calibration.jsonl"),
    num_bins: int = Query(default=5, ge=2, le=10),
    db_path: str | None = Query(default=None),
):
    """Compute Brier score, ECE, and reliability diagram buckets from numeric probabilities."""
    if run_id and run_id.strip():
        report = run_confidence_for_run_service(
            run_id.strip(), num_bins=num_bins, db_path=db_path
        )
        return report.model_dump(mode="json")

    ds_path = resolve_dataset_path(dataset_name)
    report = run_confidence_dataset_service(ds_path, num_bins=num_bins)
    return report.model_dump(mode="json")
