"""Evaluation, RAG, LLM-as-a-Judge, Calibration, and Job status routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.services import (
    available_scorers,
    evaluate_single_judge,
    get_rubric_spec,
    get_run_with_results,
    run_dataset_evaluation,
    run_interactive_evaluation,
    run_judge_calibration_suite,
)
from backend.app.api.dependencies import build_override_settings
from backend.app.api.routes.datasets import resolve_dataset_path
from backend.app.schemas import (
    CalibrationRunRequest,
    EvaluationRunRequest,
    EvaluationRunResponse,
    JudgeRunRequest,
    RagEvaluateRequest,
)
from backend.app.services import job_manager
from eval_platform.rag import RAGService

router = APIRouter(prefix="/api", tags=["evaluation-rag-judge"])


@router.get("/scorers")
def list_registered_scorers() -> dict[str, list[str]]:
    """Return available deterministic scorer names."""
    return {"scorers": available_scorers()}


@router.post("/evaluations/run", response_model=EvaluationRunResponse)
def run_evaluation(
    payload: EvaluationRunRequest,
    db_path: str | None = Query(default=None),
) -> EvaluationRunResponse:
    """Execute single-example or dataset evaluation (sync or background job)."""
    if payload.mode == "single":
        if not (payload.question or "").strip():
            raise HTTPException(
                status_code=422, detail="Question is required when mode='single'."
            )
        report = run_interactive_evaluation(
            question=payload.question or "",
            selected_scorers=payload.selected_scorers,
            answer_mode=payload.answer_mode,
            provided_answer=payload.provided_answer,
            context=payload.context,
            expected_answer=payload.expected_answer,
            expected_phrases=payload.expected_phrases,
            json_schema_text=payload.json_schema_text,
            expected_tool=payload.expected_tool,
            allow_no_context=payload.allow_no_context,
            provider_mode=payload.provider_mode,
            model_name=payload.model_name,
            run_judge=payload.run_judge,
            judge_model_name=payload.judge_model_name,
            persist=payload.persist,
            experiment_id=payload.experiment_id,
            run_name=payload.run_name,
            db_path=db_path,
        )
        return EvaluationRunResponse(
            execution_mode="sync",
            single_report=report.model_dump(mode="json"),
        )

    ds_name = (payload.dataset_name or "").strip() or "phase5_eval.jsonl"
    ds_path = resolve_dataset_path(ds_name)

    if payload.background:
        def _bg_task():
            summary, stored = run_dataset_evaluation(
                ds_path,
                provider_mode=payload.provider_mode,
                model_name=payload.model_name,
                persist=payload.persist,
                save_files=payload.save_files,
                enable_logprobs=payload.enable_logprobs,
                experiment_id=payload.experiment_id,
                run_name=payload.run_name,
                db_path=db_path,
            )
            return summary.run_id, {
                "dataset_summary": summary.model_dump(mode="json"),
                "stored_run": stored.model_dump(mode="json") if stored else None,
            }

        job = job_manager.submit(
            "dataset_evaluation",
            _bg_task,
            initial_message=f"Queued dataset evaluation for {ds_name}",
        )
        return EvaluationRunResponse(
            execution_mode="background",
            job=job.model_dump(mode="json"),
        )

    summary, stored = run_dataset_evaluation(
        ds_path,
        provider_mode=payload.provider_mode,
        model_name=payload.model_name,
        persist=payload.persist,
        save_files=payload.save_files,
        enable_logprobs=payload.enable_logprobs,
        experiment_id=payload.experiment_id,
        run_name=payload.run_name,
        db_path=db_path,
    )
    return EvaluationRunResponse(
        execution_mode="sync",
        dataset_summary=summary.model_dump(mode="json"),
        stored_run=stored.model_dump(mode="json") if stored else None,
    )


@router.get("/evaluations/{run_id}")
def get_evaluation_run(run_id: str, db_path: str | None = Query(default=None)):
    """Fetch a persisted evaluation run and all its per-case results."""
    run_obj, results = get_run_with_results(run_id, db_path=db_path)
    return {
        "run": run_obj.model_dump(mode="json"),
        "results": [r.model_dump(mode="json") for r in results],
    }


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    """Poll background execution progress and result summary for a submitted job."""
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job.model_dump(mode="json")


@router.post("/judgments/run")
def run_judgment(
    payload: JudgeRunRequest, db_path: str | None = Query(default=None)
):
    """Evaluate a single response using MockJudge or independent LLMJudge."""
    outcome, stored = evaluate_single_judge(
        question=payload.question,
        answer=payload.answer,
        context=payload.context,
        reference_answer=payload.reference_answer,
        provider_mode=payload.provider_mode,
        model_name=payload.model_name,
        persist=payload.persist,
        experiment_id=payload.experiment_id,
        run_name=payload.run_name,
        db_path=db_path,
    )
    return {
        "outcome": outcome.model_dump(mode="json"),
        "is_failure": hasattr(outcome, "error_category"),
        "stored_run": stored.model_dump(mode="json") if stored else None,
    }


@router.get("/judgments/rubric")
def get_judge_rubric():
    """Return the 1-5 evaluation rubric specification."""
    return get_rubric_spec().model_dump(mode="json")


@router.post("/judgments/calibrate")
def run_judge_calibration(
    payload: CalibrationRunRequest, db_path: str | None = Query(default=None)
):
    """Compare judge scores against human-labelled calibration examples."""
    ds_path = resolve_dataset_path(payload.dataset_name)
    report, stored = run_judge_calibration_suite(
        ds_path,
        disagreement_threshold=payload.disagreement_threshold,
        provider_mode=payload.provider_mode,
        model_name=payload.model_name,
        persist=payload.persist,
        experiment_id=payload.experiment_id,
        run_name=payload.run_name,
        db_path=db_path,
    )
    return {
        "report": report.model_dump(mode="json"),
        "stored_run": stored.model_dump(mode="json") if stored else None,
    }


@router.post("/rag/evaluate")
def evaluate_rag(payload: RagEvaluateRequest):
    """Run local TF-IDF knowledge base retrieval and grounded answer generation."""
    settings = build_override_settings(
        provider_mode=payload.provider_mode,
        llm_model=payload.model_name,
    )
    service = RAGService.from_settings(settings)
    resp = service.answer(
        payload.question,
        top_k=payload.top_k,
    )
    return resp.model_dump(mode="json")
