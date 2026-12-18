"""Pydantic schemas for LLM-as-a-Judge inputs, outputs, failures, and calibration."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from eval_platform.providers.base import TokenUsage


def _reject_non_strict_int(value: Any) -> int:
    """Reject booleans, floats, and strings so invalid scores are never silently coerced."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("score must be an exact integer between 1 and 5")
    if value < 1 or value > 5:
        raise ValueError("score must be between 1 and 5")
    return value


StrictRubricScore = Annotated[int, BeforeValidator(_reject_non_strict_int)]


def _require_non_empty(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("must be a non-empty string")
    return cleaned


NonEmptyStr = Annotated[str, AfterValidator(_require_non_empty)]


class JudgeEvaluationMethod(str, Enum):
    """Identifies whether scores came from the deterministic mock judge or a real LLM."""

    MOCK_JUDGE = "mock_judge"
    LLM_PROVIDER = "llm_provider"


class GroundednessStatus(str, Enum):
    """Explicit groundedness applicability status."""

    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"


class RubricLevel(BaseModel):
    """Definition of one score level (1–5) within a dimension rubric."""

    model_config = ConfigDict(extra="forbid")

    score: StrictRubricScore
    label: NonEmptyStr
    description: NonEmptyStr


class DimensionRubric(BaseModel):
    """Rubric specification for a single evaluation dimension."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmptyStr
    definition: NonEmptyStr
    allows_not_applicable: bool = False
    levels: dict[int, RubricLevel]


class EvaluationRubric(BaseModel):
    """Complete three-dimension rubric used by both MockJudge and LLMJudge."""

    model_config = ConfigDict(extra="forbid")

    relevance: DimensionRubric
    groundedness: DimensionRubric
    completeness: DimensionRubric


class JudgeInput(BaseModel):
    """Input payload passed to the judge for evaluating a single model answer."""

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    answer: NonEmptyStr
    context: str | list[str] | None = None
    reference_answer: str | None = None
    rubric: EvaluationRubric | None = None

    def normalized_context(self) -> str | None:
        """Return joined non-empty context text, or None if context is absent."""
        if self.context is None:
            return None
        if isinstance(self.context, str):
            cleaned = self.context.strip()
            return cleaned or None
        parts = [item.strip() for item in self.context if isinstance(item, str) and item.strip()]
        return "\n\n".join(parts) if parts else None

    def has_context(self) -> bool:
        """Return True only when non-empty retrieved context is present."""
        return self.normalized_context() is not None


class DimensionExplanations(BaseModel):
    """Per-dimension rationale explaining each assigned score."""

    model_config = ConfigDict(extra="forbid")

    relevance: NonEmptyStr
    groundedness: NonEmptyStr
    completeness: NonEmptyStr


class JudgeFlags(BaseModel):
    """Structured diagnostic flags returned alongside scores."""

    model_config = ConfigDict(extra="forbid")

    has_unsupported_claims: bool = False
    has_missing_information: bool = False
    is_mock: bool = False


class JudgeResult(BaseModel):
    """Validated structured output produced by a judge evaluation."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    relevance_score: StrictRubricScore
    groundedness_score: StrictRubricScore | None = None
    groundedness_status: GroundednessStatus
    completeness_score: StrictRubricScore
    explanations: DimensionExplanations
    overall_summary: NonEmptyStr
    flags: JudgeFlags
    judge_model: NonEmptyStr
    evaluation_method: JudgeEvaluationMethod
    provider_name: str | None = None
    usage: TokenUsage | None = None
    cost_usd: float | None = Field(default=None, ge=0.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    generation_id: str | None = None
    latency_ms: float = Field(ge=0.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _validate_groundedness_consistency(self) -> JudgeResult:
        if (
            self.groundedness_status == GroundednessStatus.NOT_APPLICABLE
            and self.groundedness_score is not None
        ):
            raise ValueError(
                "groundedness_score must be None when groundedness_status is 'not_applicable'"
            )
        if (
            self.groundedness_status == GroundednessStatus.APPLICABLE
            and self.groundedness_score is None
        ):
            raise ValueError(
                "groundedness_score is required when groundedness_status is 'applicable'"
            )
        return self


class JudgeFailure(BaseModel):
    """Structured failure returned when judge output or provider execution fails."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_category: NonEmptyStr
    error_message: NonEmptyStr
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    judge_model: NonEmptyStr
    evaluation_method: JudgeEvaluationMethod
    provider_name: str | None = None
    usage: TokenUsage | None = None
    cost_usd: float | None = Field(default=None, ge=0.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    generation_id: str | None = None
    latency_ms: float = Field(ge=0.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CalibrationExample(BaseModel):
    """Single illustrative human-labelled example for judge calibration."""

    model_config = ConfigDict(extra="forbid")

    id: NonEmptyStr
    question: NonEmptyStr
    answer: NonEmptyStr
    context: str | list[str] | None = None
    reference_answer: str | None = None
    human_relevance_score: StrictRubricScore
    human_groundedness_score: StrictRubricScore | None = None
    groundedness_status: GroundednessStatus = GroundednessStatus.APPLICABLE
    human_completeness_score: StrictRubricScore
    human_rationale: NonEmptyStr
    label_source: str = "illustrative_manual_annotation"

    @model_validator(mode="after")
    def _validate_human_groundedness(self) -> CalibrationExample:
        if (
            self.groundedness_status == GroundednessStatus.NOT_APPLICABLE
            and self.human_groundedness_score is not None
        ):
            raise ValueError(
                "human_groundedness_score must be None when groundedness_status is 'not_applicable'"
            )
        if (
            self.groundedness_status == GroundednessStatus.APPLICABLE
            and self.human_groundedness_score is None
        ):
            raise ValueError(
                "human_groundedness_score is required when groundedness_status is 'applicable'"
            )
        return self

    def to_judge_input(self) -> JudgeInput:
        """Convert this calibration example into a JudgeInput."""
        return JudgeInput(
            question=self.question,
            answer=self.answer,
            context=self.context,
            reference_answer=self.reference_answer,
        )


class CalibrationItemResult(BaseModel):
    """Per-example comparison between human labels and judge scores."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    status: Literal["ok", "error"]
    human_relevance_score: int
    judge_relevance_score: int | None = None
    relevance_abs_error: int | None = None
    relevance_exact_match: bool | None = None
    human_groundedness_score: int | None = None
    judge_groundedness_score: int | None = None
    groundedness_comparable: bool
    groundedness_abs_error: int | None = None
    groundedness_exact_match: bool | None = None
    human_completeness_score: int
    judge_completeness_score: int | None = None
    completeness_abs_error: int | None = None
    completeness_exact_match: bool | None = None
    max_abs_error: int | None = None
    has_significant_disagreement: bool = False
    human_rationale: str
    judge_summary: str | None = None
    error: str | None = None


class CalibrationReport(BaseModel):
    """Aggregated calibration report comparing judge scores against human annotations."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str
    evaluation_method: JudgeEvaluationMethod
    judge_model: str
    disagreement_threshold: int = Field(ge=1)
    total_examples: int = Field(ge=0)
    evaluated_examples: int = Field(ge=0)
    failed_examples: int = Field(ge=0)
    relevance_mae: float | None = None
    groundedness_mae: float | None = None
    groundedness_comparable_count: int = Field(ge=0)
    completeness_mae: float | None = None
    relevance_exact_agreements: int = Field(ge=0)
    groundedness_exact_agreements: int = Field(ge=0)
    completeness_exact_agreements: int = Field(ge=0)
    relevance_cohens_kappa: float | None = None
    groundedness_cohens_kappa: float | None = None
    completeness_cohens_kappa: float | None = None
    relevance_spearman: float | None = None
    groundedness_spearman: float | None = None
    completeness_spearman: float | None = None
    significant_disagreement_ids: list[str] = Field(default_factory=list)
    limitations_notice: str
    items: list[CalibrationItemResult] = Field(default_factory=list)


PairwiseWinner = Literal["A", "B", "tie"]


class PairwiseJudgeInput(BaseModel):
    """Input comparing two candidate answers (A vs. B) for the same question."""

    model_config = ConfigDict(extra="forbid")

    question: NonEmptyStr
    answer_a: NonEmptyStr
    answer_b: NonEmptyStr
    context: str | list[str] | None = None
    reference_answer: str | None = None
    model_a_label: str | None = None
    model_b_label: str | None = None

    def normalized_context(self) -> str | None:
        if self.context is None:
            return None
        if isinstance(self.context, str):
            cleaned = self.context.strip()
            return cleaned or None
        parts = [item.strip() for item in self.context if isinstance(item, str) and item.strip()]
        return "\n\n".join(parts) if parts else None


class PairwiseJudgeResult(BaseModel):
    """Validated preference verdict comparing Candidate A vs. Candidate B."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    winner: PairwiseWinner
    rationale: NonEmptyStr
    score_a: float | None = Field(default=None, ge=1.0, le=5.0)
    score_b: float | None = Field(default=None, ge=1.0, le=5.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_model: NonEmptyStr
    evaluation_method: JudgeEvaluationMethod
    provider_name: str | None = None
    usage: TokenUsage | None = None
    cost_usd: float | None = Field(default=None, ge=0.0)
    generation_id: str | None = None
    latency_ms: float = Field(ge=0.0)
    is_mock: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EnsembleJudgeResult(BaseModel):
    """Aggregated multi-judge scoring output with inter-judge disagreement flags."""

    model_config = ConfigDict(extra="forbid")

    question: str
    judges_count: int = Field(ge=1)
    successful_judges: int = Field(ge=0)
    failed_judges: int = Field(ge=0)
    disagreement_threshold: int = Field(ge=1)
    has_disagreement: bool
    disagreement_reasons: list[str] = Field(default_factory=list)
    relevance_mean: float | None = None
    groundedness_mean: float | None = None
    completeness_mean: float | None = None
    relevance_spread: int | None = Field(default=None, ge=0)
    groundedness_spread: int | None = Field(default=None, ge=0)
    completeness_spread: int | None = Field(default=None, ge=0)
    individual_results: list[JudgeResult | JudgeFailure] = Field(default_factory=list)


class PositionBiasItem(BaseModel):
    """Single A/B vs B/A swap comparison inspecting order sensitivity."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    question: str
    winner_ab: PairwiseWinner | Literal["error"]
    winner_ba_original_ref: PairwiseWinner | Literal["error"]
    consistent: bool | None = None
    bias_direction: Literal["none", "first_slot", "second_slot", "inconclusive"] = "none"


class PositionBiasMetric(BaseModel):
    """Aggregated order-consistency and position-bias rate."""

    model_config = ConfigDict(extra="forbid")

    total_pairs: int = Field(ge=0)
    evaluated_pairs: int = Field(ge=0)
    consistent_pairs: int = Field(ge=0)
    first_slot_bias_count: int = Field(ge=0)
    second_slot_bias_count: int = Field(ge=0)
    position_consistency_rate: float | None = None
    position_bias_rate: float | None = None
    items: list[PositionBiasItem] = Field(default_factory=list)


class VerbosityBiasItem(BaseModel):
    """Single concise vs. verbose-padded score comparison."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    question: str
    concise_mean_score: float | None = None
    verbose_mean_score: float | None = None
    score_inflation: float | None = None
    verbose_preferred: bool | None = None


class VerbosityBiasMetric(BaseModel):
    """Aggregated length-inflation bias metric."""

    model_config = ConfigDict(extra="forbid")

    total_pairs: int = Field(ge=0)
    evaluated_pairs: int = Field(ge=0)
    verbosity_preferred_count: int = Field(ge=0)
    verbosity_bias_rate: float | None = None
    mean_score_inflation: float | None = None
    items: list[VerbosityBiasItem] = Field(default_factory=list)


class SelfPreferenceItem(BaseModel):
    """Single candidate response rated alongside generator family metadata."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    candidate_family: str
    same_family_as_judge: bool
    mean_score: float | None = None


class SelfPreferenceMetric(BaseModel):
    """Aggregated same-family vs. cross-family score difference."""

    model_config = ConfigDict(extra="forbid")

    judge_family: str
    same_family_count: int = Field(ge=0)
    different_family_count: int = Field(ge=0)
    same_family_mean_score: float | None = None
    different_family_mean_score: float | None = None
    self_preference_delta: float | None = None
    items: list[SelfPreferenceItem] = Field(default_factory=list)


class JudgeBiasReport(BaseModel):
    """Complete judge bias diagnostic report covering position, verbosity, and self-preference."""

    model_config = ConfigDict(extra="forbid")

    judge_model: str
    evaluation_method: JudgeEvaluationMethod
    position_bias: PositionBiasMetric
    verbosity_bias: VerbosityBiasMetric
    self_preference: SelfPreferenceMetric
    limitations_notice: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
