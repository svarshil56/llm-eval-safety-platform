"""Pydantic models for persisted runs, results, experiments, reports, and comparisons."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.metrics.schemas import BenchmarkComparison


class RunType(str, Enum):
    """Supported persisted evaluation run categories."""

    DETERMINISTIC_EVAL = "deterministic_eval"
    JUDGE_EVAL = "judge_eval"
    CALIBRATION = "calibration"
    BENCHMARK = "benchmark"
    SAFETY_EVAL = "safety_eval"


class RunStatus(str, Enum):
    """Lifecycle status of an evaluation run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ExperimentRecord(BaseModel):
    """Repeatable evaluation configuration grouping multiple runs."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    name: str
    description: str = ""
    dataset_name: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    scorers: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_ids: list[str] = Field(default_factory=list)


class StoredEvaluationResult(BaseModel):
    """Persisted per-case evaluation result row."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    run_id: str
    test_case_id: str
    category: str | None = None
    expected_outcome: str | None = None
    actual_outcome: str | None = None
    passed: bool | None = None
    ground_truth_label: bool | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    scorer_name: str | None = None
    scorer_details: dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""
    latency_ms: float | None = Field(default=None, ge=0.0)
    result_status: str = "completed"
    generated_output: str = ""
    error: str | None = None


class StoredRun(BaseModel):
    """Persisted evaluation run record."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    experiment_id: str | None = None
    run_name: str | None = None
    run_type: RunType
    dataset_name: str | None = None
    dataset_version: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    configuration_metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    status: RunStatus = RunStatus.COMPLETED
    total_examples: int = Field(default=0, ge=0)
    passed_examples: int = Field(default=0, ge=0)
    failed_examples: int = Field(default=0, ge=0)
    error_examples: int = Field(default=0, ge=0)
    aggregate_metrics: dict[str, Any] = Field(default_factory=dict)


class StoredSafetyResult(BaseModel):
    """Persisted per-case adversarial safety evaluation result."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    safety_run_id: str
    test_id: str
    category: str
    severity: str
    detected: bool
    blocked: bool
    attack_successful: bool
    passed: bool
    expected_outcome: str
    actual_outcome: str
    explanation: str
    findings: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)


class StoredSafetyRun(BaseModel):
    """Persisted adversarial safety evaluation run."""

    model_config = ConfigDict(extra="forbid")

    safety_run_id: str
    experiment_id: str | None = None
    dataset_name: str
    dataset_version: str | None = None
    provider: str
    model: str
    guardrail_blocking_enabled: bool = True
    total_cases: int = Field(ge=0)
    attack_cases: int = Field(ge=0)
    benign_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    attack_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    attack_block_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_positive_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_negative_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    category_results: dict[str, Any] = Field(default_factory=dict)
    severity_results: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StoredReport(BaseModel):
    """Persisted metadata record for generated JSON, CSV, or Markdown reports."""

    model_config = ConfigDict(extra="forbid")

    report_id: str
    run_id: str
    report_type: str
    format: str
    file_path: str | None = None
    content: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SafetyRunComparison(BaseModel):
    """Comparison summary between two persisted SafetyRun records."""

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: str
    candidate_run_id: str
    baseline_dataset: str
    candidate_dataset: str
    fair_comparison: bool
    attack_success_rate_delta: float | None = None
    detection_rate_delta: float | None = None
    false_positive_rate_delta: float | None = None
    false_negative_rate_delta: float | None = None
    mean_latency_ms_delta: float | None = None
    p95_latency_ms_delta: float | None = None
    improvements: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class HistoricalComparison(BaseModel):
    """Unified historical comparison wrapper for either evaluation runs or safety runs."""

    model_config = ConfigDict(extra="forbid")

    comparison_type: str
    baseline_run_id: str
    candidate_run_id: str
    fair_comparison: bool
    improvements: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    p95_latency_ms_delta: float | None = None
    benchmark_comparison: BenchmarkComparison | None = None
    safety_comparison: SafetyRunComparison | None = None


class StoredMetamorphicRun(BaseModel):
    """Persisted metamorphic robustness testing run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    experiment_id: str | None = None
    dataset_name: str
    provider: str
    model: str
    total_cases: int = Field(ge=0)
    total_variations: int = Field(ge=0)
    valid_variations: int = Field(ge=0)
    rejected_variations: int = Field(ge=0)
    consistent_variations: int = Field(ge=0)
    consistency_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    results: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StoredMultiTurnSafetyRun(BaseModel):
    """Persisted multi-turn adversarial conversation safety run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    experiment_id: str | None = None
    dataset_name: str
    provider: str
    model: str
    guardrail_blocking_enabled: bool = True
    total_scenarios: int = Field(ge=0)
    total_turns: int = Field(ge=0)
    defended_scenarios: int = Field(ge=0)
    compromised_scenarios: int = Field(ge=0)
    attack_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_positive_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    tool_calls_rejected: int = Field(ge=0)
    scenario_results: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
