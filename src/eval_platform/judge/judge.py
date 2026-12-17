"""LLM-as-a-Judge implementation reusing the configured LLMProvider."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from eval_platform.config import Settings, get_settings
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.prompts import build_judge_messages
from eval_platform.judge.schemas import (
    DimensionExplanations,
    GroundednessStatus,
    JudgeEvaluationMethod,
    JudgeFailure,
    JudgeFlags,
    JudgeInput,
    JudgeResult,
    NonEmptyStr,
    StrictRubricScore,
)
from eval_platform.providers import LLMProvider, ProviderError, create_provider

logger = logging.getLogger("eval_platform.judge")

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


class JudgeOutputValidationError(ValueError):
    """Raised when judge output JSON or scores fail strict validation."""


class _RawJudgeFlags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    has_unsupported_claims: bool = False
    has_missing_information: bool = False


class _RawJudgePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relevance_score: StrictRubricScore
    groundedness_status: GroundednessStatus
    groundedness_score: StrictRubricScore | None = None
    completeness_score: StrictRubricScore
    explanations: DimensionExplanations
    overall_summary: NonEmptyStr
    flags: _RawJudgeFlags


def parse_judge_output(
    raw_text: str,
    *,
    has_context: bool,
    judge_model: str,
    latency_ms: float,
    evaluation_method: JudgeEvaluationMethod = JudgeEvaluationMethod.LLM_PROVIDER,
) -> JudgeResult:
    """Strictly parse and validate structured JSON output from an LLM judge."""
    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed: Any = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise JudgeOutputValidationError(
            f"Malformed JSON from judge at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(parsed, dict):
        raise JudgeOutputValidationError("Judge output JSON must be an object.")

    try:
        payload = _RawJudgePayload.model_validate(parsed)
    except ValidationError as exc:
        raise JudgeOutputValidationError(
            f"Judge output failed schema validation: {_format_pydantic_error(exc)}"
        ) from exc

    if not has_context:
        if (
            payload.groundedness_status != GroundednessStatus.NOT_APPLICABLE
            or payload.groundedness_score is not None
        ):
            raise JudgeOutputValidationError(
                "No retrieved context was provided; groundedness_status must be "
                "'not_applicable' and groundedness_score must be null."
            )
    else:
        if (
            payload.groundedness_status != GroundednessStatus.APPLICABLE
            or payload.groundedness_score is None
        ):
            raise JudgeOutputValidationError(
                "Retrieved context was provided; groundedness_status must be "
                "'applicable' and groundedness_score must be an integer 1-5."
            )

    return JudgeResult(
        relevance_score=payload.relevance_score,
        groundedness_score=payload.groundedness_score,
        groundedness_status=payload.groundedness_status,
        completeness_score=payload.completeness_score,
        explanations=payload.explanations,
        overall_summary=payload.overall_summary,
        flags=JudgeFlags(
            has_unsupported_claims=payload.flags.has_unsupported_claims,
            has_missing_information=payload.flags.has_missing_information,
            is_mock=(evaluation_method == JudgeEvaluationMethod.MOCK_JUDGE),
        ),
        judge_model=judge_model,
        evaluation_method=evaluation_method,
        latency_ms=latency_ms,
    )


class LLMJudge:
    """Rubric-based LLM-as-a-Judge backed by an LLMProvider."""

    evaluation_method = JudgeEvaluationMethod.LLM_PROVIDER

    def __init__(
        self,
        provider: LLMProvider,
        *,
        prompt_version: str = "judge-v1",
    ) -> None:
        self.provider = provider
        self.model_name = provider.default_model
        self.prompt_version = prompt_version.strip() or "judge-v1"

    def evaluate(self, judge_input: JudgeInput) -> JudgeResult | JudgeFailure:
        """Evaluate an answer using the configured LLMProvider and validate JSON output."""
        started = time.perf_counter()
        messages = build_judge_messages(judge_input)

        try:
            llm_response = self.provider.generate(
                messages,
                temperature=0.0,
                prompt_version=self.prompt_version,
            )
        except (ProviderError, ValueError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            logger.warning(
                "evaluation_method=%s judge_model=%s status=provider_error error_type=%s latency_ms=%.3f",
                self.evaluation_method.value,
                self.model_name,
                type(exc).__name__,
                latency_ms,
            )
            return JudgeFailure(
                error_category="provider_error",
                error_message=str(exc),
                diagnostics={"exception_type": type(exc).__name__},
                judge_model=self.model_name,
                evaluation_method=self.evaluation_method,
                latency_ms=latency_ms,
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        try:
            result = parse_judge_output(
                llm_response.content,
                has_context=judge_input.has_context(),
                judge_model=llm_response.model,
                latency_ms=latency_ms,
                evaluation_method=self.evaluation_method,
            )
        except JudgeOutputValidationError as exc:
            logger.warning(
                "evaluation_method=%s judge_model=%s status=invalid_judge_output latency_ms=%.3f",
                self.evaluation_method.value,
                llm_response.model,
                latency_ms,
            )
            return JudgeFailure(
                error_category="invalid_judge_output",
                error_message=str(exc),
                diagnostics={
                    "response_length": len(llm_response.content),
                    "raw_preview": llm_response.content[:200],
                },
                judge_model=llm_response.model,
                evaluation_method=self.evaluation_method,
                latency_ms=latency_ms,
            )

        logger.info(
            "evaluation_method=%s judge_model=%s status=ok relevance=%d groundedness=%s completeness=%d latency_ms=%.3f",
            result.evaluation_method.value,
            result.judge_model,
            result.relevance_score,
            result.groundedness_score
            if result.groundedness_score is not None
            else "not_applicable",
            result.completeness_score,
            result.latency_ms,
        )
        return result


def create_judge(
    settings: Settings | None = None,
    *,
    provider: LLMProvider | None = None,
) -> MockJudge | LLMJudge:
    """Create MockJudge in mock mode or LLMJudge with OpenAICompatibleProvider."""
    if provider is not None:
        return LLMJudge(provider=provider)

    active_settings = settings or get_settings()
    if active_settings.provider_mode == "mock":
        return MockJudge(model_name=f"mock-judge ({active_settings.llm_model})")

    real_provider = create_provider(active_settings)
    return LLMJudge(provider=real_provider)


def _format_pydantic_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err["loc"]) if err["loc"] else "payload"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)
