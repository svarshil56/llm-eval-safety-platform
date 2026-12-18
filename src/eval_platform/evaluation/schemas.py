"""Pydantic schemas for evaluation execution, deterministic scoring, and run summaries."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.providers.base import ToolCall
from eval_platform.tools.schemas import ToolExecutionResult, ToolInvocationLog


class CaseExecutionStatus(str, Enum):
    """Distinguishes completed evaluations from execution or scoring errors."""

    COMPLETED = "completed"
    EXECUTION_ERROR = "execution_error"
    SCORING_ERROR = "scoring_error"


class ScorerResult(BaseModel):
    """Consistent structured result returned by every deterministic scorer."""

    model_config = ConfigDict(extra="forbid")

    scorer_name: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    explanation: str
    details: dict[str, Any] = Field(default_factory=dict)


class ApplicationResult(BaseModel):
    """Captured output and execution metadata from the application under test."""

    model_config = ConfigDict(extra="forbid")

    output_text: str
    app_mode: str = "llm"
    provider: str
    model: str
    prompt_version: str | None = None
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    generation_id: str | None = None
    sequence_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    finish_reason: str | None = None
    is_mock: bool = False
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_filenames: list[str] = Field(default_factory=list)
    has_sufficient_context: bool | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolExecutionResult] = Field(default_factory=list)
    tool_logs: list[ToolInvocationLog] = Field(default_factory=list)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    generation_id: str | None = None
    sequence_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    finish_reason: str | None = None
    is_mock: bool = False


class CaseResult(BaseModel):
    """Recorded per-test-case evaluation outcome for JSONL/CSV persistence."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    test_case_id: str
    category: str
    input: str
    generated_output: str
    scorer_name: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    ground_truth_label: bool | None = None
    status: CaseExecutionStatus
    explanation: str
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    provider: str
    model: str
    prompt_version: str | None = None
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    generation_id: str | None = None
    sequence_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    finish_reason: str | None = None
    is_mock: bool = False


class EvaluationRunSummary(BaseModel):
    """Aggregated summary and file locations for a completed evaluation run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_name: str
    dataset_version: str
    provider: str
    model: str
    prompt_version: str
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    errored_cases: int = Field(ge=0)
    average_score: float = Field(ge=0.0, le=1.0)
    average_latency_ms: float = Field(ge=0.0)
    total_prompt_tokens: int | None = Field(default=None, ge=0)
    total_completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    total_cost_usd: float | None = Field(default=None, ge=0.0)
    results: list[CaseResult] = Field(default_factory=list)
    jsonl_path: Path | None = None
    csv_path: Path | None = None
