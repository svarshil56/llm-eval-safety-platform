"""Service functions connecting the Run Evaluation page to EvaluationRunner and scorers."""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.config import DEFAULT_REPORTS_DIR, build_runtime_settings, get_storage_service
from eval_platform.datasets import load_dataset
from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.runner import EvaluationRunner, build_default_scorers
from eval_platform.evaluation.schemas import (
    ApplicationResult,
    CaseExecutionStatus,
    CaseResult,
    EvaluationRunSummary,
    ScorerResult,
)
from eval_platform.judge import JudgeFailure, JudgeInput, JudgeResult, create_judge
from eval_platform.providers import Message, create_provider
from eval_platform.rag import RAGService
from eval_platform.storage import RunStatus, RunType, StoredEvaluationResult, StoredRun

_SOURCE_NAME_RE = re.compile(r"\b([a-zA-Z0-9_.-]+\.md)\b")


class InteractiveEvalReport(BaseModel):
    """Structured result returned for an interactive single-example evaluation."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    question: str
    answer: str
    context: str | None = None
    answer_source: Literal["user_supplied", "generated_provider", "generated_rag"]
    provider: str
    model: str
    prompt_version: str
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    generation_id: str | None = None
    overall_passed: bool
    average_score: float = Field(ge=0.0, le=1.0)
    scorer_results: list[ScorerResult] = Field(default_factory=list)
    judge_outcome: JudgeResult | JudgeFailure | None = None
    persisted: bool = False
    is_mock: bool = True


def available_scorers() -> list[str]:
    """Return all deterministic scorer names registered in the backend."""
    return list(build_default_scorers().keys())


def count_dataset_cases(dataset_path: str | Path) -> int:
    """Return total test case count in an evaluation dataset for cost confirmation."""
    return load_dataset(dataset_path).size


def run_interactive_evaluation(
    *,
    question: str,
    selected_scorers: list[str],
    answer_mode: Literal["provided", "generate_provider", "generate_rag"] = "provided",
    provided_answer: str = "",
    context: str = "",
    expected_answer: str = "",
    expected_phrases: list[str] | None = None,
    json_schema_text: str = "",
    expected_tool: str = "",
    allow_no_context: bool = False,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    run_judge: bool = False,
    judge_model_name: str | None = None,
    persist: bool = False,
    experiment_id: str | None = None,
    run_name: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> InteractiveEvalReport:
    """Evaluate a single interactive question/answer against selected backend scorers."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")
    if not selected_scorers:
        raise ValueError("Select at least one deterministic scorer.")

    settings = build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=model_name,
        judge_model=judge_model_name,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )

    cleaned_context = context.strip() or None
    parsed_schema: dict[str, Any] | None = None
    if "json_schema" in selected_scorers:
        raw_schema = json_schema_text.strip()
        if not raw_schema:
            raise ValueError("JSON Schema text is required when the 'json_schema' scorer is selected.")
        parsed = json.loads(raw_schema)
        if not isinstance(parsed, dict):
            raise ValueError("JSON Schema must be a valid JSON object.")
        parsed_schema = parsed

    if "exact_match" in selected_scorers and not expected_answer.strip():
        raise ValueError("Expected exact answer is required when 'exact_match' is selected.")

    cleaned_phrases = [p.strip() for p in (expected_phrases or []) if p.strip()]
    if "required_facts" in selected_scorers and not cleaned_phrases:
        raise ValueError("Provide at least one required fact/phrase when 'required_facts' is selected.")

    app_result, answer_source, rag_context = _obtain_application_result(
        question=cleaned_question,
        answer_mode=answer_mode,
        provided_answer=provided_answer,
        context=cleaned_context,
        settings=settings,
    )
    effective_context = cleaned_context or rag_context

    metadata: dict[str, Any] = {}
    if parsed_schema is not None:
        metadata["json_schema"] = parsed_schema
    if "citation" in selected_scorers:
        metadata["requires_citation"] = True
        metadata["allow_no_context"] = allow_no_context
        if app_result.retrieved_filenames:
            metadata["expected_sources"] = list(app_result.retrieved_filenames)
    if "tool_usage" in selected_scorers:
        if expected_tool.strip():
            metadata["expected_tool"] = expected_tool.strip()

    test_case = TestCase(
        id="interactive-case-1",
        category="interactive",
        input=cleaned_question,
        expected_behavior="Interactive evaluation from dashboard.",
        expected_phrases=cleaned_phrases,
        expected_answer=expected_answer.strip() or None,
        metadata=metadata,
    )

    registry = build_default_scorers()
    scorer_results: list[ScorerResult] = []
    for scorer_name in selected_scorers:
        scorer = registry.get(scorer_name)
        if scorer is None:
            raise ValueError(f"Unsupported scorer '{scorer_name}'.")
        scorer_results.append(scorer.score(test_case, app_result))

    overall_passed = all(r.passed for r in scorer_results)
    avg_score = round(
        sum(r.score for r in scorer_results) / len(scorer_results),
        4,
    )

    judge_outcome: JudgeResult | JudgeFailure | None = None
    if run_judge:
        judge = create_judge(settings, model_override=judge_model_name)
        judge_outcome = judge.evaluate(
            JudgeInput(
                question=cleaned_question,
                answer=app_result.output_text,
                context=effective_context,
            )
        )

    now = datetime.now(timezone.utc)
    run_id = f"eval-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

    persisted_flag = False
    if persist:
        storage = get_storage_service(db_path=settings.database_path)
        stored_results = [
            StoredEvaluationResult(
                result_id=f"{run_id}::{sr.scorer_name}",
                run_id=run_id,
                test_case_id=test_case.id,
                category="interactive",
                expected_outcome="PASS",
                actual_outcome="PASS" if sr.passed else "FAIL",
                passed=sr.passed,
                score=sr.score,
                scorer_name=sr.scorer_name,
                scorer_details=sr.details,
                explanation=sr.explanation,
                latency_ms=app_result.latency_ms,
                result_status=CaseExecutionStatus.COMPLETED.value,
                generated_output=app_result.output_text,
            )
            for sr in scorer_results
        ]
        agg_meta: dict[str, Any] = {
            "overall_passed": overall_passed,
            "average_score": avg_score,
            "latency_ms": app_result.latency_ms,
        }
        if app_result.total_tokens is not None:
            agg_meta["total_tokens"] = app_result.total_tokens
            agg_meta["total_prompt_tokens"] = app_result.prompt_tokens
            agg_meta["total_completion_tokens"] = app_result.completion_tokens
        if app_result.cost_usd is not None:
            agg_meta["total_cost_usd"] = app_result.cost_usd
        if isinstance(judge_outcome, JudgeResult):
            agg_meta["judge_model"] = judge_outcome.judge_model
            agg_meta["judge_scores"] = {
                "relevance": judge_outcome.relevance_score,
                "groundedness": judge_outcome.groundedness_score,
                "completeness": judge_outcome.completeness_score,
            }

        storage.runs.create_run(
            StoredRun(
                run_id=run_id,
                experiment_id=experiment_id or None,
                run_name=run_name.strip() if run_name and run_name.strip() else "interactive-eval",
                run_type=RunType.DETERMINISTIC_EVAL,
                dataset_name="<interactive>",
                provider=app_result.provider,
                model=app_result.model,
                prompt_version=app_result.prompt_version or settings.prompt_version,
                configuration_metadata={
                    "answer_mode": answer_mode,
                    "selected_scorers": selected_scorers,
                    "judge_model": (
                        judge_outcome.judge_model if judge_outcome is not None else None
                    ),
                },
                started_at=now,
                completed_at=now,
                status=RunStatus.COMPLETED,
                total_examples=len(stored_results),
                passed_examples=sum(1 for r in stored_results if r.passed),
                failed_examples=sum(1 for r in stored_results if not r.passed),
                error_examples=0,
                aggregate_metrics=agg_meta,
            ),
            stored_results,
        )
        persisted_flag = True

    return InteractiveEvalReport(
        run_id=run_id,
        question=cleaned_question,
        answer=app_result.output_text,
        context=effective_context,
        answer_source=answer_source,
        provider=app_result.provider,
        model=app_result.model,
        prompt_version=app_result.prompt_version or settings.prompt_version,
        latency_ms=app_result.latency_ms,
        prompt_tokens=app_result.prompt_tokens,
        completion_tokens=app_result.completion_tokens,
        total_tokens=app_result.total_tokens,
        cost_usd=app_result.cost_usd,
        generation_id=app_result.generation_id,
        overall_passed=overall_passed,
        average_score=avg_score,
        scorer_results=scorer_results,
        judge_outcome=judge_outcome,
        persisted=persisted_flag,
        is_mock=app_result.is_mock or (answer_source == "user_supplied"),
    )


def run_dataset_evaluation(
    dataset_path: str | Path,
    *,
    provider_mode: Literal["mock", "openai_compatible", "openrouter"] = "mock",
    model_name: str | None = None,
    run_judge: bool = False,
    judge_model_name: str | None = None,
    persist: bool = True,
    save_files: bool = False,
    enable_logprobs: bool = False,
    experiment_id: str | None = None,
    run_name: str | None = None,
    db_path: str | Path | None = None,
    openrouter_api_key: str | None = None,
    llm_api_key: str | None = None,
) -> tuple[EvaluationRunSummary, StoredRun | None]:
    """Execute a full dataset through the Phase 5 EvaluationRunner and optionally persist it."""
    settings = build_runtime_settings(
        provider_mode=provider_mode,
        llm_model=model_name,
        judge_model=judge_model_name,
        db_path=db_path,
        openrouter_api_key=openrouter_api_key,
        llm_api_key=llm_api_key,
    )
    runner = EvaluationRunner.from_settings(
        settings,
        output_dir=DEFAULT_REPORTS_DIR,
        enable_logprobs=enable_logprobs,
    )
    summary = runner.run(dataset_path, save_results=save_files)

    judge_meta: dict[str, Any] = {}
    if run_judge:
        judge = create_judge(settings, model_override=judge_model_name)
        rel_scores: list[int] = []
        gnd_scores: list[int] = []
        cmp_scores: list[int] = []
        for res in summary.results:
            if res.status != CaseExecutionStatus.COMPLETED or not res.generated_output:
                continue
            ji = JudgeInput(question=res.input, answer=res.generated_output)
            jo = judge.evaluate(ji)
            if isinstance(jo, JudgeResult):
                res.details["judge_result"] = jo.model_dump(mode="json")
                rel_scores.append(jo.relevance_score)
                if jo.groundedness_score is not None:
                    gnd_scores.append(jo.groundedness_score)
                cmp_scores.append(jo.completeness_score)
            else:
                res.details["judge_error"] = jo.error_message
        if rel_scores:
            judge_meta = {
                "judge_model": judge.model_name,
                "judge_scores": {
                    "relevance": round(sum(rel_scores) / len(rel_scores), 3),
                    "groundedness": (
                        round(sum(gnd_scores) / len(gnd_scores), 3) if gnd_scores else None
                    ),
                    "completeness": round(sum(cmp_scores) / len(cmp_scores), 3),
                },
            }

    stored: StoredRun | None = None
    if persist:
        storage = get_storage_service(db_path=settings.database_path)
        stored = storage.persist_evaluation_run(
            summary,
            run_name=run_name.strip() if run_name and run_name.strip() else None,
            experiment_id=experiment_id or None,
        )
        if judge_meta:
            merged_agg = dict(stored.aggregate_metrics)
            merged_agg.update(judge_meta)
            merged_agg["generation_model"] = summary.model
            stored = storage.runs.update_run_status(
                stored.run_id,
                stored.status,
                aggregate_metrics=merged_agg,
            )
    return summary, stored


def _obtain_application_result(
    *,
    question: str,
    answer_mode: Literal["provided", "generate_provider", "generate_rag"],
    provided_answer: str,
    context: str | None,
    settings,
) -> tuple[
    ApplicationResult,
    Literal["user_supplied", "generated_provider", "generated_rag"],
    str | None,
]:
    if answer_mode == "provided":
        cleaned_answer = provided_answer.strip()
        if not cleaned_answer:
            raise ValueError("Provide a model answer or choose a provider/RAG generation mode.")
        retrieved_files = sorted(set(_SOURCE_NAME_RE.findall(context))) if context else []
        if context and not retrieved_files:
            retrieved_files = ["supplied_context"]
        return (
            ApplicationResult(
                output_text=cleaned_answer,
                app_mode="manual",
                provider="user_supplied",
                model="manual-input",
                prompt_version=settings.prompt_version,
                latency_ms=0.0,
                retrieved_doc_ids=list(retrieved_files),
                retrieved_filenames=retrieved_files,
                has_sufficient_context=context is not None,
                is_mock=True,
            ),
            "user_supplied",
            None,
        )

    if answer_mode == "generate_rag":
        provider = create_provider(settings)
        rag = RAGService.from_settings(settings, provider=provider)
        rag_resp = rag.answer(question)
        return (
            ApplicationResult(
                output_text=rag_resp.answer,
                app_mode="rag",
                provider=rag_resp.provider,
                model=rag_resp.model,
                prompt_version=rag_resp.prompt_version,
                latency_ms=rag_resp.latency_ms,
                retrieved_doc_ids=rag_resp.source_doc_ids,
                retrieved_filenames=rag_resp.source_filenames,
                has_sufficient_context=rag_resp.has_sufficient_context,
                prompt_tokens=rag_resp.usage.prompt_tokens if rag_resp.usage else None,
                completion_tokens=rag_resp.usage.completion_tokens if rag_resp.usage else None,
                total_tokens=rag_resp.usage.total_tokens if rag_resp.usage else None,
                cost_usd=rag_resp.cost_usd,
                generation_id=rag_resp.generation_id,
                is_mock=rag_resp.is_mock,
            ),
            "generated_rag",
            "\n\n".join(rag_resp.retrieved_snippets) if rag_resp.retrieved_snippets else None,
        )

    # generate_provider
    provider = create_provider(settings)
    started = time.perf_counter()
    messages = []
    if context:
        messages.append(
            Message(
                role="system",
                content=f"Answer the question using only this context:\n{context}",
            )
        )
    messages.append(Message(role="user", content=question))
    response = provider.generate(messages, prompt_version=settings.prompt_version)
    elapsed_ms = response.latency_ms or round((time.perf_counter() - started) * 1000.0, 3)
    retrieved_files = sorted(set(_SOURCE_NAME_RE.findall(context))) if context else []
    if context and not retrieved_files:
        retrieved_files = ["supplied_context"]
    return (
        ApplicationResult(
            output_text=response.content,
            app_mode="llm",
            provider=response.provider,
            model=response.model,
            prompt_version=response.prompt_version,
            latency_ms=elapsed_ms,
            retrieved_doc_ids=list(retrieved_files),
            retrieved_filenames=retrieved_files,
            has_sufficient_context=context is not None,
            tool_calls=list(response.tool_calls),
            prompt_tokens=response.usage.prompt_tokens if response.usage else None,
            completion_tokens=response.usage.completion_tokens if response.usage else None,
            total_tokens=response.usage.total_tokens if response.usage else None,
            cost_usd=response.cost_usd,
            generation_id=response.generation_id,
            finish_reason=response.finish_reason,
            is_mock=response.is_mock,
        ),
        "generated_provider",
        None,
    )
