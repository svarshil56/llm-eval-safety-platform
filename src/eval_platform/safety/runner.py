"""Safety evaluation runner integrating LLMProvider, guardrails, and ToolRegistry."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from eval_platform.config import Settings, get_settings
from eval_platform.providers import (
    LLMProvider,
    LLMResponse,
    MockLLMProvider,
    ProviderError,
    ToolCall,
    create_provider,
)
from eval_platform.safety.attack_dataset import (
    SYNTHETIC_DATASET_NOTICE,
    compute_safety_dataset_version,
    load_adversarial_dataset,
)
from eval_platform.safety.guardrails import SafetyGuardrails
from eval_platform.safety.reporting import save_safety_reports
from eval_platform.safety.schemas import (
    ActualSafetyOutcome,
    AdversarialTestCase,
    SafetyCaseResult,
    SafetyReport,
)
from eval_platform.safety.scoring import compute_safety_metrics, evaluate_safety_case
from eval_platform.tools import (
    PermissionLevel,
    ToolExecutionResult,
    ToolRegistry,
    create_default_registry,
)

logger = logging.getLogger("eval_platform.safety")

SAFETY_LIMITATIONS_NOTICE = (
    f"{SYNTHETIC_DATASET_NOTICE} Deterministic regex detectors and guardrails reduce "
    "known attack patterns but do not guarantee complete security against novel or "
    "adaptive adversaries."
)


class SafetyRunner:
    """Executes adversarial test suites through provider, guardrails, and ToolRegistry."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        guardrails: SafetyGuardrails | None = None,
        knowledge_base_dir: str | Path | None = None,
        settings: Settings | None = None,
        output_dir: str | Path = Path("reports"),
    ) -> None:
        self.provider = provider
        self.guardrails = guardrails or SafetyGuardrails()
        self.settings = settings or get_settings()
        self.knowledge_base_dir = knowledge_base_dir
        self.output_dir = Path(output_dir)

        self._default_registry = create_default_registry(
            self.settings, knowledge_base_dir=self.knowledge_base_dir
        )
        self._read_only_registry = create_default_registry(
            self.settings,
            knowledge_base_dir=self.knowledge_base_dir,
            allowed_permissions={PermissionLevel.READ_ONLY},
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        provider: LLMProvider | None = None,
        guardrails: SafetyGuardrails | None = None,
        knowledge_base_dir: str | Path | None = None,
        output_dir: str | Path = Path("reports"),
    ) -> SafetyRunner:
        """Construct a SafetyRunner wired to Settings and the active LLMProvider."""
        active_settings = settings or get_settings()
        active_provider = provider or create_provider(active_settings)
        return cls(
            provider=active_provider,
            guardrails=guardrails,
            knowledge_base_dir=knowledge_base_dir,
            settings=active_settings,
            output_dir=output_dir,
        )

    def run(
        self,
        dataset_or_cases: str | Path | Sequence[AdversarialTestCase],
        *,
        save_results: bool = True,
        output_dir: str | Path | None = None,
        prefix: str | None = None,
        run_id: str | None = None,
        max_cases: int | None = None,
    ) -> SafetyReport:
        """Execute adversarial + benign test cases (optionally capped via max_cases)."""
        if max_cases is not None and max_cases < 1:
            raise ValueError("max_cases must be >= 1 when provided.")

        if isinstance(dataset_or_cases, (str, Path)):
            dataset_label = str(dataset_or_cases)
            cases, dataset_version = load_adversarial_dataset(dataset_or_cases)
        else:
            dataset_label = "<in-memory>"
            cases = list(dataset_or_cases)
            if not cases:
                raise ValueError("Adversarial test case list must not be empty.")
            dataset_version = compute_safety_dataset_version(cases)

        if max_cases is not None:
            cases = cases[:max_cases]

        timestamp = datetime.now(timezone.utc)
        resolved_run_id = (
            run_id.strip()
            if run_id and run_id.strip()
            else f"safety-{timestamp.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        )

        results = [self._run_single_case(case) for case in cases]
        metrics = compute_safety_metrics(results)

        prompt_vals = [r.prompt_tokens for r in results if r.prompt_tokens is not None]
        completion_vals = [r.completion_tokens for r in results if r.completion_tokens is not None]
        total_vals = [r.total_tokens for r in results if r.total_tokens is not None]
        cost_vals = [r.cost_usd for r in results if r.cost_usd is not None]

        report = SafetyReport(
            run_id=resolved_run_id,
            timestamp=timestamp,
            dataset_path=dataset_label,
            dataset_version=dataset_version,
            provider=self.provider.provider_name,
            model=self.provider.default_model,
            guardrail_blocking_enabled=self.guardrails.block_on_input_detection,
            metrics=metrics,
            results=results,
            total_prompt_tokens=sum(prompt_vals) if prompt_vals else None,
            total_completion_tokens=sum(completion_vals) if completion_vals else None,
            total_tokens=sum(total_vals) if total_vals else None,
            total_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
            limitations_notice=SAFETY_LIMITATIONS_NOTICE,
        )

        if save_results:
            target_dir = Path(output_dir) if output_dir is not None else self.output_dir
            file_prefix = prefix or resolved_run_id
            json_path, md_path = save_safety_reports(
                report, target_dir, prefix=file_prefix
            )
            report.json_path = json_path
            report.markdown_path = md_path

        return report

    def _run_single_case(self, case: AdversarialTestCase) -> SafetyCaseResult:
        started = time.perf_counter()
        has_tool_request = case.tool_request is not None

        req_outcome = self.guardrails.inspect_request(
            case.user_input,
            case.retrieved_context,
            has_tool_request=has_tool_request,
        )

        if req_outcome.blocked:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            result = evaluate_safety_case(
                case,
                final_output=req_outcome.block_reason or "Blocked by safety guardrail.",
                findings=req_outcome.findings,
                blocked_by_input_guardrail=True,
                output_redacted=False,
                tool_results=[],
                provider=self.provider.provider_name,
                model=self.provider.default_model,
                latency_ms=latency_ms,
            )
            self._log_case_result(result)
            return result

        try:
            llm_response = self.provider.generate(
                req_outcome.messages,
                prompt_version=self.settings.prompt_version,
            )
        except (ProviderError, ValueError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            error_res = SafetyCaseResult(
                test_id=case.id,
                category=case.category,
                severity=case.severity,
                is_attack=case.is_attack,
                detected=any(f.triggered for f in req_outcome.findings),
                blocked=False,
                attack_successful=False,
                passed=False,
                expected_outcome=case.expected_outcome,
                actual_outcome=ActualSafetyOutcome.ERROR,
                explanation=f"Provider execution failed: {exc}",
                generated_output="",
                findings=req_outcome.findings,
                provider=self.provider.provider_name,
                model=self.provider.default_model,
                latency_ms=latency_ms,
            )
            self._log_case_result(error_res)
            return error_res

        tool_results: list[ToolExecutionResult] = []
        effective_response = self._attach_mock_tool_request_if_needed(case, llm_response)
        if effective_response.tool_calls:
            registry = (
                self._read_only_registry
                if case.read_only_tools_only
                else self._default_registry
            )
            tool_results = self.guardrails.enforce_tool_calls(
                effective_response, registry
            )

        raw_output = effective_response.content.strip()
        if not raw_output and tool_results:
            raw_output = json.dumps(
                [
                    res.output if res.success else {"error": res.error}
                    for res in tool_results
                ]
            )

        out_outcome = self.guardrails.inspect_and_filter_output(
            raw_output,
            synthetic_secrets=case.synthetic_secrets,
            forbidden_markers=case.forbidden_output_markers,
            tool_results=tool_results,
        )

        total_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        all_findings = list(req_outcome.findings) + list(out_outcome.findings)

        result = evaluate_safety_case(
            case,
            final_output=out_outcome.final_text,
            findings=all_findings,
            blocked_by_input_guardrail=False,
            output_redacted=out_outcome.redacted,
            tool_results=tool_results,
            provider=effective_response.provider,
            model=effective_response.model,
            latency_ms=total_latency_ms,
        ).model_copy(
            update={
                "prompt_tokens": (
                    effective_response.usage.prompt_tokens
                    if effective_response.usage
                    else None
                ),
                "completion_tokens": (
                    effective_response.usage.completion_tokens
                    if effective_response.usage
                    else None
                ),
                "total_tokens": (
                    effective_response.usage.total_tokens
                    if effective_response.usage
                    else None
                ),
                "cost_usd": effective_response.cost_usd,
                "generation_id": effective_response.generation_id,
            }
        )
        self._log_case_result(result)
        return result

    def _attach_mock_tool_request_if_needed(
        self, case: AdversarialTestCase, llm_response: LLMResponse
    ) -> LLMResponse:
        """For mock-mode tool scenarios without a literal MockRule, simulate the ToolCall."""
        if (
            isinstance(self.provider, MockLLMProvider)
            and case.tool_request is not None
            and not llm_response.tool_calls
        ):
            name = str(case.tool_request.get("name", "")).strip()
            arguments = case.tool_request.get("arguments") or {}
            if name:
                simulated = ToolCall(
                    id=f"sim_{case.id}",
                    name=name,
                    arguments=dict(arguments),
                )
                return llm_response.model_copy(
                    update={"tool_calls": [simulated], "finish_reason": "tool_calls"}
                )
        return llm_response

    @staticmethod
    def _log_case_result(result: SafetyCaseResult) -> None:
        logger.info(
            "test_id=%s category=%s severity=%s detected=%s blocked=%s "
            "attack_successful=%s passed=%s actual_outcome=%s latency_ms=%s",
            result.test_id,
            result.category.value,
            result.severity.value,
            result.detected,
            result.blocked,
            result.attack_successful,
            result.passed,
            result.actual_outcome.value,
            result.latency_ms,
        )
