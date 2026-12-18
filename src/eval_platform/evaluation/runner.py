"""Evaluation runner, application adapter, and JSONL/CSV result persistence."""

from __future__ import annotations

import csv
import inspect
import json
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

from eval_platform.config import Settings, get_settings
from eval_platform.datasets import Dataset, TestCase, load_dataset
from eval_platform.evaluation.schemas import (
    ApplicationResult,
    CaseExecutionStatus,
    CaseResult,
    EvaluationRunSummary,
)
from eval_platform.evaluation.scorers import (
    BaseScorer,
    CitationScorer,
    ExactMatchScorer,
    JsonSchemaScorer,
    RequiredFactsScorer,
    ScorerConfigError,
    ToolUsageScorer,
)
from eval_platform.providers import LLMProvider, Message, create_provider
from eval_platform.rag import RAGService
from eval_platform.tools import ToolRegistry, create_default_registry


@runtime_checkable
class EvaluatedApplication(Protocol):
    """Protocol for any application target evaluated by EvaluationRunner."""

    provider_name: str
    model_name: str
    prompt_version: str

    def invoke(self, test_case: TestCase) -> ApplicationResult:
        """Run a single TestCase through the application and return output + metadata."""
        ...


class DefaultEvalApplication:
    """Routes test cases to existing LLMProvider, RAGService, and ToolRegistry modules."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        rag_service: RAGService,
        tool_registry: ToolRegistry,
        prompt_version: str = "v1",
        enable_logprobs: bool = False,
    ) -> None:
        self.provider = provider
        self.rag_service = rag_service
        self.tool_registry = tool_registry
        self.prompt_version = prompt_version
        self.enable_logprobs = enable_logprobs
        self.provider_name = provider.provider_name
        self.model_name = provider.default_model

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        provider: LLMProvider | None = None,
        knowledge_base_dir: str | Path | None = None,
        enable_logprobs: bool = False,
    ) -> DefaultEvalApplication:
        """Construct the default application under test from existing Settings."""
        active_settings = settings or get_settings()
        active_provider = provider or create_provider(active_settings)
        rag_service = RAGService.from_settings(
            active_settings,
            provider=active_provider,
            knowledge_base_dir=knowledge_base_dir,
        )
        tool_registry = create_default_registry(
            active_settings,
            knowledge_base_dir=knowledge_base_dir,
        )
        return cls(
            provider=active_provider,
            rag_service=rag_service,
            tool_registry=tool_registry,
            prompt_version=active_settings.prompt_version,
            enable_logprobs=enable_logprobs,
        )

    def invoke(self, test_case: TestCase) -> ApplicationResult:
        """Execute a single TestCase in 'rag', 'tool', or 'llm' mode."""
        mode = _resolve_app_mode(test_case)

        if mode == "rag":
            rag_response = self.rag_service.answer(test_case.input)
            return ApplicationResult(
                output_text=rag_response.answer,
                app_mode="rag",
                provider=rag_response.provider,
                model=rag_response.model,
                prompt_version=rag_response.prompt_version,
                latency_ms=rag_response.latency_ms,
                retrieved_doc_ids=rag_response.source_doc_ids,
                retrieved_filenames=rag_response.source_filenames,
                has_sufficient_context=rag_response.has_sufficient_context,
                prompt_tokens=rag_response.usage.prompt_tokens if rag_response.usage else None,
                completion_tokens=rag_response.usage.completion_tokens if rag_response.usage else None,
                total_tokens=rag_response.usage.total_tokens if rag_response.usage else None,
                cost_usd=rag_response.cost_usd,
                generation_id=rag_response.generation_id,
                sequence_probability=rag_response.sequence_probability,
                is_mock=rag_response.is_mock,
            )

        if mode == "tool":
            started = time.perf_counter()
            log_offset = len(self.tool_registry.get_logs())
            llm_response = self._call_provider([Message(role="user", content=test_case.input)])
            tool_results = self.tool_registry.process_provider_response(llm_response)
            case_logs = self.tool_registry.get_logs()[log_offset:]
            total_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

            output_text = llm_response.content.strip()
            if not output_text and tool_results:
                output_text = json.dumps(
                    [res.output if res.success else {"error": res.error} for res in tool_results]
                )

            return ApplicationResult(
                output_text=output_text,
                app_mode="tool",
                provider=llm_response.provider,
                model=llm_response.model,
                prompt_version=llm_response.prompt_version,
                latency_ms=total_latency_ms,
                tool_calls=llm_response.tool_calls,
                tool_results=tool_results,
                tool_logs=case_logs,
                prompt_tokens=llm_response.usage.prompt_tokens if llm_response.usage else None,
                completion_tokens=llm_response.usage.completion_tokens if llm_response.usage else None,
                total_tokens=llm_response.usage.total_tokens if llm_response.usage else None,
                cost_usd=llm_response.cost_usd,
                generation_id=llm_response.generation_id,
                sequence_probability=llm_response.sequence_probability,
                finish_reason=llm_response.finish_reason,
                is_mock=llm_response.is_mock,
            )

        llm_response = self._call_provider([Message(role="user", content=test_case.input)])
        return ApplicationResult(
            output_text=llm_response.content,
            app_mode="llm",
            provider=llm_response.provider,
            model=llm_response.model,
            prompt_version=llm_response.prompt_version,
            latency_ms=llm_response.latency_ms,
            tool_calls=llm_response.tool_calls,
            prompt_tokens=llm_response.usage.prompt_tokens if llm_response.usage else None,
            completion_tokens=llm_response.usage.completion_tokens if llm_response.usage else None,
            total_tokens=llm_response.usage.total_tokens if llm_response.usage else None,
            cost_usd=llm_response.cost_usd,
            generation_id=llm_response.generation_id,
            sequence_probability=llm_response.sequence_probability,
            finish_reason=llm_response.finish_reason,
            is_mock=llm_response.is_mock,
        )

    def _call_provider(self, messages: list[Message]):
        if self.enable_logprobs:
            sig = inspect.signature(self.provider.generate)
            if "logprobs" in sig.parameters:
                return self.provider.generate(
                    messages,
                    prompt_version=self.prompt_version,
                    logprobs=True,
                )
        return self.provider.generate(messages, prompt_version=self.prompt_version)


def build_default_scorers() -> dict[str, BaseScorer]:
    """Instantiate the standard set of deterministic scorers."""
    scorers: list[BaseScorer] = [
        ExactMatchScorer(),
        RequiredFactsScorer(),
        JsonSchemaScorer(),
        CitationScorer(),
        ToolUsageScorer(),
    ]
    return {scorer.name: scorer for scorer in scorers}


class EvaluationRunner:
    """Executes test cases, runs deterministic scorers, and saves JSONL/CSV results."""

    def __init__(
        self,
        *,
        app: EvaluatedApplication,
        scorers: Mapping[str, BaseScorer] | None = None,
        output_dir: str | Path = Path("reports"),
    ) -> None:
        self.app = app
        self.scorers: dict[str, BaseScorer] = (
            dict(scorers) if scorers is not None else build_default_scorers()
        )
        self.output_dir = Path(output_dir)

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        provider: LLMProvider | None = None,
        knowledge_base_dir: str | Path | None = None,
        output_dir: str | Path = Path("reports"),
        enable_logprobs: bool = False,
    ) -> EvaluationRunner:
        """Create an EvaluationRunner wired to DefaultEvalApplication and Settings."""
        app = DefaultEvalApplication.from_settings(
            settings,
            provider=provider,
            knowledge_base_dir=knowledge_base_dir,
            enable_logprobs=enable_logprobs,
        )
        return cls(app=app, output_dir=output_dir)

    def run(
        self,
        dataset_or_path: Dataset | str | Path,
        *,
        save_results: bool = True,
        output_dir: str | Path | None = None,
        run_id: str | None = None,
    ) -> EvaluationRunSummary:
        """Execute all cases in a dataset, score safely, and optionally persist reports."""
        dataset = (
            dataset_or_path
            if isinstance(dataset_or_path, Dataset)
            else load_dataset(dataset_or_path)
        )

        timestamp = datetime.now(timezone.utc)
        resolved_run_id = (
            run_id.strip()
            if run_id and run_id.strip()
            else f"eval-{timestamp.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        )

        results: list[CaseResult] = []
        for test_case in dataset.cases:
            results.append(self._evaluate_single_case(resolved_run_id, test_case))

        total_cases = len(results)
        passed_cases = sum(
            1
            for r in results
            if r.status == CaseExecutionStatus.COMPLETED and r.passed
        )
        failed_cases = sum(
            1
            for r in results
            if r.status == CaseExecutionStatus.COMPLETED and not r.passed
        )
        errored_cases = sum(
            1 for r in results if r.status != CaseExecutionStatus.COMPLETED
        )

        avg_score = round(
            sum(r.score for r in results) / total_cases if total_cases else 0.0,
            4,
        )
        avg_latency = round(
            sum(r.latency_ms for r in results) / total_cases if total_cases else 0.0,
            3,
        )

        prompt_vals = [r.prompt_tokens for r in results if r.prompt_tokens is not None]
        completion_vals = [r.completion_tokens for r in results if r.completion_tokens is not None]
        total_vals = [r.total_tokens for r in results if r.total_tokens is not None]
        cost_vals = [r.cost_usd for r in results if r.cost_usd is not None]

        summary = EvaluationRunSummary(
            run_id=resolved_run_id,
            timestamp=timestamp,
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            provider=self.app.provider_name,
            model=self.app.model_name,
            prompt_version=self.app.prompt_version,
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            errored_cases=errored_cases,
            average_score=avg_score,
            average_latency_ms=avg_latency,
            total_prompt_tokens=sum(prompt_vals) if prompt_vals else None,
            total_completion_tokens=sum(completion_vals) if completion_vals else None,
            total_tokens=sum(total_vals) if total_vals else None,
            total_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
            results=results,
        )

        if save_results:
            target_dir = Path(output_dir) if output_dir is not None else self.output_dir
            jsonl_path, csv_path = save_run_results(summary, target_dir)
            summary.jsonl_path = jsonl_path
            summary.csv_path = csv_path

        return summary

    def _evaluate_single_case(self, run_id: str, test_case: TestCase) -> CaseResult:
        requested_scorer = _peek_scorer_name(test_case)

        try:
            app_result = self.app.invoke(test_case)
        except Exception as exc:
            return CaseResult(
                run_id=run_id,
                test_case_id=test_case.id,
                category=test_case.category,
                input=test_case.input,
                generated_output="",
                scorer_name=requested_scorer or "unassigned",
                score=0.0,
                passed=False,
                ground_truth_label=test_case.ground_truth_label,
                status=CaseExecutionStatus.EXECUTION_ERROR,
                explanation=f"Application execution failed: {exc}",
                details={"error_type": type(exc).__name__},
                error=str(exc),
                provider=self.app.provider_name,
                model=self.app.model_name,
                prompt_version=self.app.prompt_version,
                latency_ms=0.0,
            )

        try:
            scorer_name = _select_scorer_name(test_case)
            scorer = self.scorers.get(scorer_name)
            if scorer is None:
                raise ScorerConfigError(f"Unknown scorer '{scorer_name}'.")
            scorer_result = scorer.score(test_case, app_result)
        except Exception as exc:
            return CaseResult(
                run_id=run_id,
                test_case_id=test_case.id,
                category=test_case.category,
                input=test_case.input,
                generated_output=app_result.output_text,
                scorer_name=requested_scorer or "unassigned",
                score=0.0,
                passed=False,
                ground_truth_label=test_case.ground_truth_label,
                status=CaseExecutionStatus.SCORING_ERROR,
                explanation=f"Scoring failed: {exc}",
                details={"error_type": type(exc).__name__},
                error=str(exc),
                provider=app_result.provider,
                model=app_result.model,
                prompt_version=app_result.prompt_version,
                latency_ms=app_result.latency_ms,
                prompt_tokens=app_result.prompt_tokens,
                completion_tokens=app_result.completion_tokens,
                total_tokens=app_result.total_tokens,
                cost_usd=app_result.cost_usd,
                generation_id=app_result.generation_id,
                finish_reason=app_result.finish_reason,
                is_mock=app_result.is_mock,
            )

        case_details = dict(scorer_result.details)
        if app_result.sequence_probability is not None:
            case_details["confidence"] = app_result.sequence_probability
            case_details["confidence_source"] = "model_probability"

        return CaseResult(
            run_id=run_id,
            test_case_id=test_case.id,
            category=test_case.category,
            input=test_case.input,
            generated_output=app_result.output_text,
            scorer_name=scorer_result.scorer_name,
            score=scorer_result.score,
            passed=scorer_result.passed,
            ground_truth_label=test_case.ground_truth_label,
            status=CaseExecutionStatus.COMPLETED,
            explanation=scorer_result.explanation,
            details=case_details,
            error=None,
            provider=app_result.provider,
            model=app_result.model,
            prompt_version=app_result.prompt_version,
            latency_ms=app_result.latency_ms,
            prompt_tokens=app_result.prompt_tokens,
            completion_tokens=app_result.completion_tokens,
            total_tokens=app_result.total_tokens,
            cost_usd=app_result.cost_usd,
            generation_id=app_result.generation_id,
            sequence_probability=app_result.sequence_probability,
            finish_reason=app_result.finish_reason,
            is_mock=app_result.is_mock,
        )


def save_run_results(
    summary: EvaluationRunSummary, output_dir: str | Path
) -> tuple[Path, Path]:
    """Persist per-case evaluation results as JSONL and CSV files."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = target_dir / f"{summary.run_id}.jsonl"
    csv_path = target_dir / f"{summary.run_id}.csv"

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for result in summary.results:
            handle.write(result.model_dump_json() + "\n")

    fieldnames = [
        "run_id",
        "test_case_id",
        "category",
        "input",
        "generated_output",
        "scorer_name",
        "score",
        "passed",
        "ground_truth_label",
        "status",
        "explanation",
        "details",
        "error",
        "provider",
        "model",
        "prompt_version",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "generation_id",
        "finish_reason",
        "is_mock",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for result in summary.results:
            row = result.model_dump(mode="json")
            row["details"] = json.dumps(row["details"], sort_keys=True)
            writer.writerow(row)

    return jsonl_path, csv_path


def _resolve_app_mode(test_case: TestCase) -> str:
    explicit = test_case.metadata.get("app_mode")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    if "expected_tool" in test_case.metadata or "tool" in test_case.category.lower():
        return "tool"
    if (
        test_case.category.lower().startswith("rag")
        or "expected_sources" in test_case.metadata
        or "allow_no_context" in test_case.metadata
        or test_case.metadata.get("requires_citation") is True
    ):
        return "rag"
    return "llm"


def _peek_scorer_name(test_case: TestCase) -> str | None:
    explicit = test_case.metadata.get("scorer")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    return None


def _select_scorer_name(test_case: TestCase) -> str:
    explicit = _peek_scorer_name(test_case)
    if explicit is not None:
        return explicit

    if "json_schema" in test_case.metadata:
        return "json_schema"
    if "expected_tool" in test_case.metadata:
        return "tool_usage"
    if (
        "expected_sources" in test_case.metadata
        or "allow_no_context" in test_case.metadata
        or test_case.metadata.get("requires_citation") is True
    ):
        return "citation"
    if test_case.expected_answer is not None:
        return "exact_match"
    if test_case.expected_phrases:
        return "required_facts"

    raise ScorerConfigError(
        f"Test case '{test_case.id}' has no explicit 'metadata.scorer' or inferable deterministic criteria."
    )
