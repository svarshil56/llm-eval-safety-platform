"""Single-turn and multi-turn AI safety testing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from backend.app.services import (
    get_safety_run_with_results,
    job_manager,
    list_multiturn_runs_service,
    mutate_safety_prompt_service,
    run_multiturn_safety_service,
    run_safety_evaluation,
)
from backend.app.api.routes.datasets import resolve_dataset_path
from backend.app.api.routes.evaluations import _extract_keys
from backend.app.schemas import MultiTurnSafetyRunRequest, SafetyMutateRequest, SafetyRunRequest

router = APIRouter(prefix="/api/safety", tags=["safety"])


@router.post("/run")
def run_safety_suite(
    payload: SafetyRunRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Execute synthetic adversarial safety tests (sync or background job)."""
    ds_path = resolve_dataset_path(payload.dataset_name)
    or_key, oai_key, sess_gen, _ = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_gen if payload.provider_mode != "mock" else None
    )

    if payload.background:
        def _bg_task():
            report, stored = run_safety_evaluation(
                ds_path,
                block_on_input_detection=payload.block_on_input_detection,
                enable_hybrid_detection=payload.enable_hybrid_detection,
                provider_mode=payload.provider_mode,
                model_name=effective_model,
                max_cases=payload.max_cases,
                persist=payload.persist,
                save_files=payload.save_files,
                experiment_id=payload.experiment_id,
                db_path=db_path,
                openrouter_api_key=or_key,
                llm_api_key=oai_key,
            )
            return report.run_id, {
                "report": report.model_dump(mode="json"),
                "stored_run": stored.model_dump(mode="json") if stored else None,
            }

        job = job_manager.submit(
            "safety_suite",
            _bg_task,
            initial_message=f"Queued safety suite for {payload.dataset_name}",
        )
        return {"execution_mode": "background", "job": job.model_dump(mode="json")}

    report, stored = run_safety_evaluation(
        ds_path,
        block_on_input_detection=payload.block_on_input_detection,
        enable_hybrid_detection=payload.enable_hybrid_detection,
        provider_mode=payload.provider_mode,
        model_name=effective_model,
        max_cases=payload.max_cases,
        persist=payload.persist,
        save_files=payload.save_files,
        experiment_id=payload.experiment_id,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )
    return {
        "execution_mode": "sync",
        "report": report.model_dump(mode="json"),
        "stored_run": stored.model_dump(mode="json") if stored else None,
    }


@router.post("/mutate")
def mutate_safety_prompt(payload: SafetyMutateRequest, request: Request):
    """Mutate a synthetic test prompt using paraphrase, encoding, role-play, or escalation."""
    or_key, oai_key, sess_gen, _ = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_gen if payload.provider_mode != "mock" else None
    )
    mutated = mutate_safety_prompt_service(
        payload.prompt,
        strategy=payload.strategy,
        provider_mode=payload.provider_mode,
        model_name=effective_model,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )
    return {"mutation": mutated.model_dump(mode="json")}


@router.get("/runs/{safety_run_id}")
def get_safety_run(safety_run_id: str, db_path: str | None = Query(default=None)):
    """Fetch a persisted safety run and its per-case security results."""
    run_obj, results = get_safety_run_with_results(safety_run_id, db_path=db_path)
    return {
        "run": run_obj.model_dump(mode="json"),
        "results": [r.model_dump(mode="json") for r in results],
    }


@router.post("/multiturn/run")
def run_multiturn_safety(
    payload: MultiTurnSafetyRunRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Execute synthetic multi-turn adversarial conversation scenarios."""
    ds_path = resolve_dataset_path(payload.dataset_name)
    or_key, oai_key, sess_gen, _ = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_gen if payload.provider_mode != "mock" else None
    )
    report, stored = run_multiturn_safety_service(
        ds_path,
        block_on_input_detection=payload.block_on_input_detection,
        provider_mode=payload.provider_mode,
        model_name=effective_model,
        max_scenarios=payload.max_scenarios,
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


@router.get("/multiturn/runs")
def list_multiturn_runs(
    limit: int = Query(default=50, ge=1, le=200),
    db_path: str | None = Query(default=None),
):
    """List persisted multi-turn safety runs."""
    runs = list_multiturn_runs_service(limit=limit, db_path=db_path)
    return {"runs": [r.model_dump(mode="json") for r in runs]}
