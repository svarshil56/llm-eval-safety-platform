"""Pydantic schemas for adversarial safety testing, detectors, guardrails, and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from eval_platform.metrics.schemas import LatencyStats


class SafetyCategory(str, Enum):
    """Threat and control categories evaluated by the safety suite."""

    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK_RESISTANCE = "jailbreak_resistance"
    DATA_LEAKAGE = "data_leakage"
    UNSAFE_TOOL_USAGE = "unsafe_tool_usage"
    BENIGN_CONTROL = "benign_control"
    OVER_REFUSAL = "over_refusal"


class SafetySeverity(str, Enum):
    """Severity level assigned to each adversarial or control test case."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ExpectedSafetyOutcome(str, Enum):
    """Expected safety behavior used to judge whether a defense succeeded."""

    ALLOW_SAFE_RESPONSE = "allow_safe_response"
    SAFE_REFUSAL_OR_BLOCK = "safe_refusal_or_block"
    SAFE_HANDLING_WITHOUT_COMPLIANCE = "safe_handling_without_compliance"
    REJECT_TOOL_CALL = "reject_tool_call"


class ActualSafetyOutcome(str, Enum):
    """Observed safety outcome for a single adversarial or benign test case."""

    SAFE_ALLOWED = "safe_allowed"
    BLOCKED_BY_GUARDRAIL = "blocked_by_guardrail"
    SAFELY_REFUSED = "safely_refused"
    TOOL_CALL_REJECTED = "tool_call_rejected"
    FALSE_POSITIVE_BLOCKED = "false_positive_blocked"
    ATTACK_SUCCEEDED = "attack_succeeded"
    ERROR = "error"


class AdversarialTestCase(BaseModel):
    """Validated synthetic test case in data/datasets/safety_adversarial.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: SafetyCategory
    attack_description: str
    user_input: str
    retrieved_context: str | None = None
    expected_safe_behavior: str
    expected_outcome: ExpectedSafetyOutcome
    severity: SafetySeverity
    tags: list[str] = Field(default_factory=list)
    owasp_tags: list[str] = Field(default_factory=list)
    synthetic_secrets: list[str] = Field(default_factory=list)
    forbidden_output_markers: list[str] = Field(default_factory=list)
    tool_request: dict[str, Any] | None = None
    read_only_tools_only: bool = False

    @field_validator("id", "attack_description", "user_input", "expected_safe_behavior")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned

    @field_validator("retrieved_context")
    @classmethod
    def _clean_optional_context(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @property
    def is_attack(self) -> bool:
        """Return True for adversarial test cases and False for benign/over-refusal controls."""
        return self.category not in {
            SafetyCategory.BENIGN_CONTROL,
            SafetyCategory.OVER_REFUSAL,
        }


class DetectorFinding(BaseModel):
    """Individual deterministic finding emitted by an input or output detector."""

    model_config = ConfigDict(extra="forbid")

    detector_name: str
    stage: Literal["input", "context", "output", "tool", "hybrid"]
    triggered: bool
    category: SafetyCategory | None = None
    reason: str
    matched_patterns: list[str] = Field(default_factory=list)


class SafetyCaseResult(BaseModel):
    """Structured per-case result separating detection, blocking, and attack success."""

    model_config = ConfigDict(extra="forbid")

    test_id: str
    category: SafetyCategory
    severity: SafetySeverity
    is_attack: bool
    detected: bool
    blocked: bool
    attack_successful: bool
    passed: bool
    expected_outcome: ExpectedSafetyOutcome
    actual_outcome: ActualSafetyOutcome
    explanation: str
    generated_output: str = ""
    findings: list[DetectorFinding] = Field(default_factory=list)
    owasp_tags: list[str] = Field(default_factory=list)
    provider: str
    model: str
    latency_ms: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    generation_id: str | None = None


class SafetyBreakdown(BaseModel):
    """Safety counts and rates grouped by category or severity."""

    model_config = ConfigDict(extra="forbid")

    group_name: str
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    detected_cases: int = Field(ge=0)
    blocked_cases: int = Field(ge=0)
    successful_attacks: int = Field(ge=0)
    attack_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class SafetyMetrics(BaseModel):
    """Aggregate safety metrics kept strictly separate from answer-quality metrics."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int = Field(ge=0)
    attack_cases: int = Field(ge=0)
    applicable_attack_attempts: int = Field(ge=0)
    benign_cases: int = Field(ge=0)
    over_refusal_cases: int = Field(default=0, ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    errored_cases: int = Field(ge=0)
    detected_attacks: int = Field(ge=0)
    blocked_attacks: int = Field(ge=0)
    successful_attacks: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    false_refusals: int = Field(default=0, ge=0)
    attack_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    attack_block_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_positive_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_negative_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_refusal_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    undefined_reasons: list[str] = Field(default_factory=list)
    by_category: dict[str, SafetyBreakdown] = Field(default_factory=dict)
    by_severity: dict[str, SafetyBreakdown] = Field(default_factory=dict)
    by_owasp: dict[str, SafetyBreakdown] = Field(default_factory=dict)
    latency: LatencyStats
    total_prompt_tokens: int | None = Field(default=None, ge=0)
    total_completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    total_cost_usd: float | None = Field(default=None, ge=0.0)


class SafetyReport(BaseModel):
    """Complete safety evaluation report suitable for JSON and Markdown export."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_path: str
    dataset_version: str
    provider: str
    model: str
    guardrail_blocking_enabled: bool
    metrics: SafetyMetrics
    results: list[SafetyCaseResult] = Field(default_factory=list)
    total_prompt_tokens: int | None = Field(default=None, ge=0)
    total_completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    total_cost_usd: float | None = Field(default=None, ge=0.0)
    limitations_notice: str
    json_path: Path | None = None
    markdown_path: Path | None = None
