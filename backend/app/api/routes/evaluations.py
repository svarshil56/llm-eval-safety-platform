"""Evaluation, RAG, LLM-as-a-Judge, Calibration, and Job status routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from backend.app.services import (
    available_scorers,
    evaluate_ensemble_judge,
    evaluate_pairwise_judge,
    evaluate_single_judge,
    get_rubric_spec,
    get_run_with_results,
    job_manager,
    list_tracked_runs,
    run_dataset_evaluation,
    run_interactive_evaluation,
    run_judge_bias_audit_service,
    run_judge_calibration_suite,
)
from backend.app.api.dependencies import build_override_settings, resolve_session_context
from backend.app.api.routes.datasets import resolve_dataset_path
from backend.app.schemas import (
    CalibrationRunRequest,
    EnsembleJudgeRequest,
    EvaluationRunRequest,
    EvaluationRunResponse,
    JudgeBiasRequest,
    JudgeRunRequest,
    PairwiseJudgeRequest,
    RagCompareRequest,
    RagEvaluateRequest,
    RepeatedEvalRequest,
)
from eval_platform.evaluation import EvaluationRunner, run_repeated_evaluation
from eval_platform.judge import JudgeInput, JudgeResult, create_judge
from eval_platform.rag import RAGService, compare_retrievers, compute_faithfulness

router = APIRouter(prefix="/api", tags=["evaluation-rag-judge"])


def _extract_keys(request: Request) -> tuple[str | None, str | None, str | None, str | None]:
    """Extract per-session secret keys and default models without ever logging secrets."""
    ctx = resolve_session_context(request)
    or_key: str | None = None
    oai_key: str | None = None
    if ctx.credential_source == "session":
        or_key = ctx.openrouter_api_key.get_secret_value() if ctx.openrouter_api_key else ""
        oai_key = ctx.llm_api_key.get_secret_value() if ctx.llm_api_key else ""
    elif ctx.session_record and ctx.session_record.env_fallback_disabled:
        or_key = ""
        oai_key = ""
    return or_key, oai_key, ctx.generation_model, ctx.judge_model


@router.get("/scorers")
def list_registered_scorers() -> dict[str, list[str]]:
    """Return available deterministic scorer names."""
    return {"scorers": available_scorers()}


@router.get("/evaluations")
def list_evaluations(
    limit: int = Query(default=100, ge=1, le=500),
    db_path: str | None = Query(default=None),
):
    """List persisted deterministic and judge evaluation runs."""
    runs = list_tracked_runs(limit=limit, db_path=db_path)
    return {"evaluations": [r.model_dump(mode="json") for r in runs]}


@router.post("/evaluations/run", response_model=EvaluationRunResponse)
def run_evaluation(
    payload: EvaluationRunRequest,
    request: Request,
    db_path: str | None = Query(default=None),
) -> EvaluationRunResponse:
    """Execute single-example or dataset evaluation (sync or background job)."""
    or_key, oai_key, sess_gen, sess_judge = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_gen if payload.provider_mode != "mock" else None
    )
    effective_judge = (payload.judge_model_name or "").strip() or (
        sess_judge if payload.provider_mode != "mock" else None
    )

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
            model_name=effective_model,
            run_judge=payload.run_judge,
            judge_model_name=effective_judge,
            persist=payload.persist,
            experiment_id=payload.experiment_id,
            run_name=payload.run_name,
            db_path=db_path,
            openrouter_api_key=or_key,
            llm_api_key=oai_key,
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
                model_name=effective_model,
                run_judge=payload.run_judge,
                judge_model_name=effective_judge,
                persist=payload.persist,
                save_files=payload.save_files,
                enable_logprobs=payload.enable_logprobs,
                experiment_id=payload.experiment_id,
                run_name=payload.run_name,
                db_path=db_path,
                openrouter_api_key=or_key,
                llm_api_key=oai_key,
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
        model_name=effective_model,
        run_judge=payload.run_judge,
        judge_model_name=effective_judge,
        persist=payload.persist,
        save_files=payload.save_files,
        enable_logprobs=payload.enable_logprobs,
        experiment_id=payload.experiment_id,
        run_name=payload.run_name,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )
    return EvaluationRunResponse(
        execution_mode="sync",
        dataset_summary=summary.model_dump(mode="json"),
        stored_run=stored.model_dump(mode="json") if stored else None,
    )


@router.post("/evaluations/repeated")
def run_repeated_eval(payload: RepeatedEvalRequest, request: Request):
    """Run an evaluation dataset N>=2 times to measure variance and case flakiness."""
    ctx = resolve_session_context(request)
    ds_path = resolve_dataset_path(payload.dataset_name)
    settings = build_override_settings(
        provider_mode=payload.provider_mode,
        llm_model=payload.model_name,
        session_ctx=ctx,
    )
    runner = EvaluationRunner.from_settings(settings)
    rep = run_repeated_evaluation(
        runner, ds_path, repeats=payload.repeats, save_results=False
    )
    return {"repeated_summary": rep.model_dump(mode="json")}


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
    payload: JudgeRunRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Evaluate a single response using MockJudge or independent LLMJudge."""
    or_key, oai_key, _, sess_judge = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_judge if payload.provider_mode != "mock" else None
    )
    outcome, stored = evaluate_single_judge(
        question=payload.question,
        answer=payload.answer,
        context=payload.context,
        reference_answer=payload.reference_answer,
        provider_mode=payload.provider_mode,
        model_name=effective_model,
        persist=payload.persist,
        experiment_id=payload.experiment_id,
        run_name=payload.run_name,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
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
    payload: CalibrationRunRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Compare judge scores against human-labelled calibration examples."""
    or_key, oai_key, _, sess_judge = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_judge if payload.provider_mode != "mock" else None
    )
    ds_path = resolve_dataset_path(payload.dataset_name)
    report, stored = run_judge_calibration_suite(
        ds_path,
        disagreement_threshold=payload.disagreement_threshold,
        provider_mode=payload.provider_mode,
        model_name=effective_model,
        persist=payload.persist,
        experiment_id=payload.experiment_id,
        run_name=payload.run_name,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )
    return {
        "report": report.model_dump(mode="json"),
        "stored_run": stored.model_dump(mode="json") if stored else None,
    }


@router.post("/judgments/pairwise")
def run_pairwise_judgment(
    payload: PairwiseJudgeRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Compare Candidate A vs. Candidate B using MockJudge or configured LLMJudge."""
    or_key, oai_key, _, sess_judge = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_judge if payload.provider_mode != "mock" else None
    )
    outcome = evaluate_pairwise_judge(
        question=payload.question,
        answer_a=payload.answer_a,
        answer_b=payload.answer_b,
        context=payload.context,
        reference_answer=payload.reference_answer,
        provider_mode=payload.provider_mode,
        model_name=effective_model,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )
    return {
        "outcome": outcome.model_dump(mode="json"),
        "is_failure": hasattr(outcome, "error_category"),
    }


@router.post("/judgments/bias")
def run_judge_bias_audit(
    payload: JudgeBiasRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Audit position bias, verbosity bias, and self-preference on the selected judge."""
    or_key, oai_key, _, sess_judge = _extract_keys(request)
    effective_model = (payload.model_name or "").strip() or (
        sess_judge if payload.provider_mode != "mock" else None
    )
    report = run_judge_bias_audit_service(
        provider_mode=payload.provider_mode,
        model_name=effective_model,
        judge_family=payload.judge_family,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )
    return {"report": report.model_dump(mode="json")}


@router.post("/judgments/ensemble")
def run_ensemble_judgment(
    payload: EnsembleJudgeRequest,
    request: Request,
    db_path: str | None = Query(default=None),
):
    """Evaluate one answer with 2+ judges and flag inter-judge disagreement."""
    or_key, oai_key, _, _ = _extract_keys(request)
    result = evaluate_ensemble_judge(
        question=payload.question,
        answer=payload.answer,
        context=payload.context,
        reference_answer=payload.reference_answer,
        provider_mode=payload.provider_mode,
        judge_models=payload.judge_models,
        disagreement_threshold=payload.disagreement_threshold,
        db_path=db_path,
        openrouter_api_key=or_key,
        llm_api_key=oai_key,
    )
    return {"result": result.model_dump(mode="json")}


@router.post("/rag/evaluate")
def evaluate_rag(payload: RagEvaluateRequest, request: Request):
    """Run local RAG retrieval (TF-IDF or embedding), grounded generation, and faithfulness scoring."""
    ctx = resolve_session_context(request)
    settings = build_override_settings(
        provider_mode=payload.provider_mode,
        llm_model=payload.model_name,
        judge_model=payload.judge_model_name,
        session_ctx=ctx,
    )
    service = RAGService.from_settings(settings, retriever_type=payload.retriever_type)
    resp = service.answer(payload.question, top_k=payload.top_k)
    data = resp.model_dump(mode="json")

    failure_attribution = "none"
    if not resp.has_sufficient_context:
        failure_attribution = "retrieval_miss_or_out_of_scope"

    judge_outcome_payload = None
    active_judge = None
    if payload.run_judge:
        active_judge = create_judge(settings, model_override=payload.judge_model_name)
        joined_ctx = "\n\n".join(resp.retrieved_snippets) if resp.retrieved_snippets else None
        jo = active_judge.evaluate(
            JudgeInput(
                question=payload.question,
                answer=resp.answer,
                context=joined_ctx,
            )
        )
        judge_outcome_payload = jo.model_dump(mode="json")
        if (
            isinstance(jo, JudgeResult)
            and resp.has_sufficient_context
            and (jo.groundedness_score is not None and jo.groundedness_score <= 2 or jo.flags.has_unsupported_claims)
        ):
            failure_attribution = "generation_ungrounded"

    faithfulness, faithfulness_method = compute_faithfulness(
        resp.answer,
        resp.retrieved_snippets,
        question=payload.question,
        judge=active_judge,
    )
    data["judge_outcome"] = judge_outcome_payload
    data["failure_attribution"] = failure_attribution
    data["faithfulness"] = faithfulness
    data["faithfulness_method"] = faithfulness_method
    return data


@router.post("/rag/compare")
def compare_rag_retrievers(payload: RagCompareRequest, request: Request):
    """Compare TF-IDF and Embedding retrievers side by side on a query or dataset."""
    ctx = resolve_session_context(request)
    settings = build_override_settings(
        provider_mode=payload.provider_mode,
        llm_model=payload.model_name,
        judge_model=payload.judge_model_name,
        session_ctx=ctx,
    )
    ds_path = (
        None
        if (payload.question and payload.question.strip())
        else resolve_dataset_path(payload.dataset_name or "sample_rag_eval.jsonl")
    )
    comparison = compare_retrievers(
        question=payload.question,
        dataset_path=ds_path,
        settings=settings,
        top_k=payload.top_k,
        run_judge=payload.run_judge,
        judge_model_name=payload.judge_model_name,
    )
    return {"comparison": comparison.model_dump(mode="json")}
