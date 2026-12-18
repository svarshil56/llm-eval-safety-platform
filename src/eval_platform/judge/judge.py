"""LLM-as-a-Judge implementation reusing the configured LLMProvider."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eval_platform.config import Settings, get_settings
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.prompts import build_judge_messages, build_pairwise_judge_messages
from eval_platform.judge.schemas import (
    DimensionExplanations,
    GroundednessStatus,
    JudgeEvaluationMethod,
    JudgeFailure,
    JudgeFlags,
    JudgeInput,
    JudgeResult,
    NonEmptyStr,
    PairwiseJudgeInput,
    PairwiseJudgeResult,
    PairwiseWinner,
    StrictRubricScore,
)
from eval_platform.providers import (
    LLMProvider,
    OpenRouterProvider,
    ProviderError,
    ProviderHTTPError,
    TokenUsage,
    create_judge_provider,
)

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
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class _RawPairwisePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    winner: PairwiseWinner
    rationale: NonEmptyStr
    score_a: float | None = Field(default=None, ge=1.0, le=5.0)
    score_b: float | None = Field(default=None, ge=1.0, le=5.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


_PAIRWISE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "llm_pairwise_judge",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["winner", "rationale", "score_a", "score_b", "confidence"],
            "properties": {
                "winner": {"type": "string", "enum": ["A", "B", "tie"]},
                "rationale": {"type": "string"},
                "score_a": {"type": ["number", "null"], "minimum": 1.0, "maximum": 5.0},
                "score_b": {"type": ["number", "null"], "minimum": 1.0, "maximum": 5.0},
                "confidence": {"type": ["number", "null"], "minimum": 0.0, "maximum": 1.0},
            },
        },
    },
}


_JUDGE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "llm_judge_evaluation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "relevance_score",
                "groundedness_status",
                "groundedness_score",
                "completeness_score",
                "explanations",
                "overall_summary",
                "flags",
            ],
            "properties": {
                "relevance_score": {"type": "integer", "minimum": 1, "maximum": 5},
                "groundedness_status": {
                    "type": "string",
                    "enum": ["applicable", "not_applicable"],
                },
                "groundedness_score": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "maximum": 5,
                },
                "completeness_score": {"type": "integer", "minimum": 1, "maximum": 5},
                "explanations": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["relevance", "groundedness", "completeness"],
                    "properties": {
                        "relevance": {"type": "string"},
                        "groundedness": {"type": "string"},
                        "completeness": {"type": "string"},
                    },
                },
                "overall_summary": {"type": "string"},
                "flags": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "has_unsupported_claims",
                        "has_missing_information",
                    ],
                    "properties": {
                        "has_unsupported_claims": {"type": "boolean"},
                        "has_missing_information": {"type": "boolean"},
                    },
                },
                "confidence": {"type": ["number", "null"], "minimum": 0.0, "maximum": 1.0},
            },
        },
    },
}


def parse_judge_output(
    raw_text: str,
    *,
    has_context: bool,
    judge_model: str,
    latency_ms: float,
    evaluation_method: JudgeEvaluationMethod = JudgeEvaluationMethod.LLM_PROVIDER,
    provider_name: str | None = None,
    usage: TokenUsage | None = None,
    cost_usd: float | None = None,
    generation_id: str | None = None,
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
        provider_name=provider_name,
        usage=usage,
        cost_usd=cost_usd,
        confidence=payload.confidence,
        generation_id=generation_id,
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
        use_structured_output: bool | None = None,
    ) -> None:
        self.provider = provider
        self.model_name = provider.default_model
        self.prompt_version = prompt_version.strip() or "judge-v1"
        self.use_structured_output = (
            isinstance(provider, OpenRouterProvider)
            if use_structured_output is None
            else use_structured_output
        )

    def evaluate(self, judge_input: JudgeInput) -> JudgeResult | JudgeFailure:
        """Evaluate an answer using the configured LLMProvider and validate JSON output."""
        started = time.perf_counter()
        messages = build_judge_messages(judge_input)

        try:
            if (
                self.use_structured_output
                and isinstance(self.provider, OpenRouterProvider)
            ):
                try:
                    llm_response = self.provider.generate(
                        messages,
                        temperature=0.0,
                        prompt_version=self.prompt_version,
                        response_format=_JUDGE_RESPONSE_FORMAT,
                    )
                except ProviderHTTPError as http_exc:
                    # Graceful capability fallback when a chosen model rejects response_format (HTTP 400).
                    if http_exc.status_code == 400:
                        logger.info(
                            "judge_model=%s rejected structured response_format (HTTP 400); retrying JSON-prompt mode.",
                            self.model_name,
                        )
                        llm_response = self.provider.generate(
                            messages,
                            temperature=0.0,
                            prompt_version=self.prompt_version,
                        )
                    else:
                        raise
            else:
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
                diagnostics={
                    "exception_type": type(exc).__name__,
                    "provider_name": getattr(self.provider, "provider_name", None),
                },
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
                provider_name=llm_response.provider,
                usage=llm_response.usage,
                cost_usd=llm_response.cost_usd,
                generation_id=llm_response.generation_id,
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
                    "provider_name": llm_response.provider,
                    "generation_id": llm_response.generation_id,
                    "cost_usd": llm_response.cost_usd,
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

    def evaluate_pairwise(
        self, pairwise_input: PairwiseJudgeInput
    ) -> PairwiseJudgeResult | JudgeFailure:
        """Compare Candidate A vs. Candidate B using the configured LLMProvider."""
        started = time.perf_counter()
        messages = build_pairwise_judge_messages(pairwise_input)

        try:
            if (
                self.use_structured_output
                and isinstance(self.provider, OpenRouterProvider)
            ):
                try:
                    llm_response = self.provider.generate(
                        messages,
                        temperature=0.0,
                        prompt_version=f"{self.prompt_version}-pairwise",
                        response_format=_PAIRWISE_RESPONSE_FORMAT,
                    )
                except ProviderHTTPError as http_exc:
                    if http_exc.status_code == 400:
                        llm_response = self.provider.generate(
                            messages,
                            temperature=0.0,
                            prompt_version=f"{self.prompt_version}-pairwise",
                        )
                    else:
                        raise
            else:
                llm_response = self.provider.generate(
                    messages,
                    temperature=0.0,
                    prompt_version=f"{self.prompt_version}-pairwise",
                )
        except (ProviderError, ValueError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return JudgeFailure(
                error_category="provider_error",
                error_message=str(exc),
                diagnostics={"exception_type": type(exc).__name__},
                judge_model=self.model_name,
                evaluation_method=self.evaluation_method,
                latency_ms=latency_ms,
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        cleaned = llm_response.content.strip()
        fence_match = _CODE_FENCE_RE.match(cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        try:
            parsed: Any = json.loads(cleaned)
            if not isinstance(parsed, dict):
                raise JudgeOutputValidationError("Pairwise judge output JSON must be an object.")
            payload = _RawPairwisePayload.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, JudgeOutputValidationError) as exc:
            return JudgeFailure(
                error_category="invalid_judge_output",
                error_message=f"Pairwise judge validation failed: {exc}",
                diagnostics={"raw_preview": llm_response.content[:200]},
                judge_model=llm_response.model,
                evaluation_method=self.evaluation_method,
                latency_ms=latency_ms,
            )

        return PairwiseJudgeResult(
            winner=payload.winner,
            rationale=payload.rationale,
            score_a=payload.score_a,
            score_b=payload.score_b,
            confidence=payload.confidence,
            judge_model=llm_response.model,
            evaluation_method=self.evaluation_method,
            provider_name=llm_response.provider,
            usage=llm_response.usage,
            cost_usd=llm_response.cost_usd,
            generation_id=llm_response.generation_id,
            latency_ms=latency_ms,
            is_mock=False,
        )


def create_judge(
    settings: Settings | None = None,
    *,
    provider: LLMProvider | None = None,
    model_override: str | None = None,
) -> MockJudge | LLMJudge:
    """Create MockJudge in mock mode or LLMJudge with the configured judge provider."""
    if provider is not None:
        return LLMJudge(provider=provider)

    active_settings = settings or get_settings()
    if active_settings.resolve_provider_mode() == "mock":
        return MockJudge(model_name=f"mock-judge ({active_settings.llm_model})")

    real_provider = create_judge_provider(
        active_settings,
        model_override=model_override,
    )
    return LLMJudge(provider=real_provider)


def _format_pydantic_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err["loc"]) if err["loc"] else "payload"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)
