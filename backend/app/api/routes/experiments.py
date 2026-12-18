"""Dashboard summary, experiments, run history, comparisons, and intelligence routes."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request

from backend.app.services import (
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
    run_dataset_evaluation,
    run_metamorphic_service,
    run_regression_service,
    update_failure_review_service,
)
from backend.app.api.dependencies import get_api_storage
from backend.app.api.routes.datasets import resolve_dataset_path
from backend.app.api.routes.evaluations import _extract_keys
from backend.app.schemas import (
    CompareRunsRequest,
    ExperimentCreateRequest,
    FailureReviewRequest,
    MetamorphicRunRequest,
    MultiModelBenchmarkRequest,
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


@router.get("/experiments/{experiment_id}")
def get_experiment_detail(
    experiment_id: str, db_path: str | None = Query(default=None)
):
    """Fetch one experiment alongside all associated evaluation and safety runs."""
    storage = get_api_storage(db_path=db_path)
    exp = storage.experiments.get(experiment_id)
    associated_eval = []
    associated_safety = []
    for rid in exp.run_ids:
        try:
            associated_eval.append(storage.runs.get_run(rid).model_dump(mode="json"))
        except RecordNotFoundError:
            try:
                associated_safety.append(
                    storage.safety_runs.get_safety_run(rid).model_dump(mode="json")
                )
            except RecordNotFoundError:
                pass
    return {
        "experiment": exp.model_dump(mode="json"),
        "evaluation_runs": associated_eval,
        "safety_runs": associated_safety,
    }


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
            require_statistical_significance=payload.require_statistical_significance,
            db_path=db_path,
        )
    return {
        "comparison": comparison.model_dump(mode="json"),
        "regression": regression.model_dump(mode="json") if regression else None,
    }


@router.post("/compare/models")
def compare_multiple_models(
    payload: MultiModelBenchmarkRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Run one dataset against 2-4 model targets and summarize quality/latency/cost trade-offs."""
    ds_path = resolve_dataset_path(payload.dataset_name)
    or_key, oai_key, _, sess_judge = _extract_keys(request)
    effective_judge = (payload.judge_model_name or "").strip() or sess_judge

    entries: list[dict[str, Any]] = []
    for target in payload.targets:
        summary, stored = run_dataset_evaluation(
            ds_path,
            provider_mode=target.provider_mode,
            model_name=target.model_name,
            run_judge=payload.run_judge,
            judge_model_name=effective_judge if payload.run_judge else None,
            persist=payload.persist,
            run_name=target.label or f"compare-{target.model_name or target.provider_mode}",
            db_path=db_path,
            openrouter_api_key=or_key,
            llm_api_key=oai_key,
        )
        pass_rate = summary.passed_cases / summary.total_cases if summary.total_cases else None
        judge_scores = (
            stored.aggregate_metrics.get("judge_scores") if stored else None
        )
        entries.append(
            {
                "label": target.label or f"{summary.provider}:{summary.model}",
                "run_id": summary.run_id,
                "provider": summary.provider,
                "model": summary.model,
                "is_mock": summary.provider == "mock",
                "judge_model": (
                    stored.aggregate_metrics.get("judge_model") if stored else None
                ),
                "total_cases": summary.total_cases,
                "passed_cases": summary.passed_cases,
                "failed_cases": summary.failed_cases,
                "pass_rate": pass_rate,
                "average_score": summary.average_score,
                "average_latency_ms": summary.average_latency_ms,
                "total_tokens": summary.total_tokens,
                "total_cost_usd": summary.total_cost_usd,
                "judge_scores": judge_scores,
            }
        )

    tradeoff_notes: list[str] = []
    valid_pass = [e for e in entries if e["pass_rate"] is not None]
    if valid_pass:
        best_acc = max(valid_pass, key=lambda e: float(e["pass_rate"]))
        fastest = min(entries, key=lambda e: float(e["average_latency_ms"]))
        tradeoff_notes.append(
            f"Highest pass rate on {payload.dataset_name}: {best_acc['label']} ({best_acc['pass_rate'] * 100:.1f}%)."
        )
        tradeoff_notes.append(
            f"Lowest average latency: {fastest['label']} ({fastest['average_latency_ms']:.2f} ms)."
        )
    tradeoff_notes.append(
        "Model choice depends on your dataset, latency budget, safety posture, and available cost telemetry—no single universal winner is declared."
    )

    pairwise_comparison = None
    if payload.persist and len(entries) >= 2:
        pairwise_comparison = compare_runs_by_id(
            entries[0]["run_id"], entries[1]["run_id"], db_path=db_path
        ).model_dump(mode="json")

    return {
        "dataset_name": payload.dataset_name,
        "entries": entries,
        "tradeoff_notes": tradeoff_notes,
        "pairwise_comparison": pairwise_comparison,
    }


@router.get("/intelligence/failures")
def get_failure_analysis(
    request: Request,
    run_id: str | None = Query(default=None),
    use_judge: bool = Query(default=False),
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = Query(default="mock"),
    judge_model_name: str | None = Query(default=None),
    db_path: str | None = Query(default=None),
):
    """Classify and group observed failures across persisted evaluation runs."""
    or_key, oai_key, _, sess_judge = _extract_keys(request)
    run_ids = [run_id] if run_id and run_id.strip() else None
    report = analyze_failures_service(
        run_ids=run_ids,
        use_judge=use_judge,
        provider_mode=provider_mode,
        judge_model_name=judge_model_name or (sess_judge if provider_mode != "mock" else None),
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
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
    payload: MetamorphicRunRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Run metamorphic robustness perturbations with optional judge entailment."""
    or_key, oai_key, sess_gen, _ = _extract_keys(request)
    ds_path = resolve_dataset_path(payload.dataset_name)
    report, stored = run_metamorphic_service(
        ds_path,
        max_cases=payload.max_cases,
        provider_mode=payload.provider_mode,
        model_name=(payload.model_name or "").strip() or (sess_gen if payload.provider_mode != "mock" else None),
        use_judge=payload.use_judge,
        persist=payload.persist,
        experiment_id=payload.experiment_id,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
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
