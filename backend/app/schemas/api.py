"""Pydantic request and response schemas for the FastAPI REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    """Consistent structured error envelope returned by all API exception handlers."""

    model_config = ConfigDict(extra="forbid")

    error: str
    detail: str
    status_code: int
    request_path: str | None = None


class HealthResponse(BaseModel):
    """Service readiness and non-secret runtime metadata."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    service: str = "AI Eval Studio API"
    version: str = "0.2.0"
    effective_provider_mode: str
    main_model: str
    judge_model: str
    openrouter_api_key_configured: bool
    openai_api_key_configured: bool
    database_path: str
    database_exists: bool
    schema_version: int | None = None
    timestamp: datetime


class SafeSettingsResponse(BaseModel):
    """Non-secret runtime settings exposed to the UI Settings page."""

    model_config = ConfigDict(extra="forbid")

    app_env: str
    log_level: str
    effective_provider_mode: str
    provider_mode: str
    llm_provider: str | None = None
    llm_mock_mode: bool | None = None
    main_model: str
    judge_model: str
    openrouter_base_url: str
    openrouter_model: str
    openrouter_judge_model: str
    openrouter_max_tokens: int | None = None
    openrouter_temperature: float
    openrouter_max_retries: int
    llm_timeout_seconds: float
    prompt_version: str
    mock_latency_ms: float
    openrouter_api_key_configured: bool
    api_key_configured: bool
    database_path: str
    database_exists: bool
    rag_top_k: int


# ---------------------------------------------------------------------------
# Dynamic Session Provider Configuration & Models Catalog
# ---------------------------------------------------------------------------


class ProviderConnectRequest(BaseModel):
    """Connect an OpenRouter or OpenAI-compatible API key into an isolated session."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["openrouter", "openai_compatible"] = "openrouter"
    api_key: str = Field(..., min_length=4, max_length=512)
    generation_model: str | None = None
    judge_model: str | None = None
    verify_connection: bool = False


class ProviderStatusResponse(BaseModel):
    """Sanitized session connection state returned to the browser (never includes secret key)."""

    model_config = ConfigDict(extra="forbid")

    connected: bool
    credential_source: Literal["session", "env_fallback", "none"]
    provider: Literal["openrouter", "openai_compatible"] | None = None
    masked_key: str | None = None
    generation_model: str | None = None
    judge_model: str | None = None
    expires_at: datetime | None = None
    base_url: str = "https://openrouter.ai/api/v1"


class ProviderModelsUpdateRequest(BaseModel):
    """Persist selected generation and judge models in the current server session."""

    model_config = ConfigDict(extra="forbid")

    generation_model: str | None = None
    judge_model: str | None = None


class ModelCatalogItem(BaseModel):
    """Configured or dynamic model entry with pricing, context length, and capabilities."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    name: str
    provider: str
    role: Literal["main", "judge", "both"]
    description: str
    requires_api_key: bool
    available: bool
    is_mock: bool
    context_length: int | None = None
    prompt_price_per_million: float | None = None
    completion_price_per_million: float | None = None
    is_free: bool = False
    capabilities: list[str] = Field(default_factory=list)
    supports_json_mode: bool = False
    supports_tools: bool = False


class ModelsCatalogResponse(BaseModel):
    """Dynamic model catalog response."""

    model_config = ConfigDict(extra="forbid")

    effective_provider_mode: str
    catalog_source: Literal["openrouter_live", "configured_fallback"]
    total_count: int
    catalog_error: str | None = None
    models: list[ModelCatalogItem]


class ProviderTestRequest(BaseModel):
    """Request to verify connectivity for Mock, OpenRouter, or OpenAI-compatible provider."""

    model_config = ConfigDict(extra="forbid")

    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    role: Literal["main", "judge"] = "main"
    model_name: str | None = None
    api_key_override: str | None = None
    prompt: str = Field(
        default="In one short sentence, what does HTTP status code 201 mean?",
        min_length=1,
        max_length=1000,
    )


class ProviderTestResponse(BaseModel):
    """Result of a single connectivity verification probe without mock fallback."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    provider: str
    model: str
    is_mock: bool
    latency_ms: float
    response_preview: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Model Playground
# ---------------------------------------------------------------------------


class PlaygroundGenerateRequest(BaseModel):
    """Single prompt playground generation request."""

    model_config = ConfigDict(extra="forbid")

    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    system_prompt: str = "You are a helpful, accurate AI assistant."
    prompt: str = Field(..., min_length=1, max_length=8000)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=16, le=8192)


class PlaygroundOutputItem(BaseModel):
    """Structured single model playground output with honest telemetry."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    is_mock: bool
    content: str | None = None
    finish_reason: str | None = None
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    cost_source: Literal["api_usage", "catalog_estimate", "unavailable"] = "unavailable"
    error: str | None = None


class PlaygroundCompareRequest(BaseModel):
    """Side-by-side 2-model comparison request on the same prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str = "You are a helpful, accurate AI assistant."
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=16, le=8192)
    left_provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    left_model: str | None = None
    right_provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    right_model: str | None = None


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class DatasetSummaryItem(BaseModel):
    """Metadata summary for a discovered evaluation, safety, or calibration dataset."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["eval", "safety", "calibration", "confidence", "multiturn", "other"]
    format: Literal["jsonl", "csv"]
    size_bytes: int
    record_count: int | None = None
    version: str | None = None
    categories: dict[str, int] = Field(default_factory=dict)
    valid: bool = True
    validation_error: str | None = None


class DatasetListResponse(BaseModel):
    """List of datasets stored in data/datasets."""

    model_config = ConfigDict(extra="forbid")

    datasets: list[DatasetSummaryItem]


class DatasetPreviewResponse(BaseModel):
    """Detailed validation summary and record preview for one dataset."""

    model_config = ConfigDict(extra="forbid")

    summary: DatasetSummaryItem
    records: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Evaluations, RAG & LLM-as-a-Judge
# ---------------------------------------------------------------------------


class EvaluationRunRequest(BaseModel):
    """Unified request supporting both single interactive checks and dataset runs."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["single", "dataset"] = "dataset"
    dataset_name: str | None = None
    question: str | None = None
    answer_mode: Literal["provided", "generate_provider", "generate_rag"] = "provided"
    provided_answer: str = ""
    context: str = ""
    expected_answer: str = ""
    expected_phrases: list[str] = Field(default_factory=list)
    json_schema_text: str = ""
    expected_tool: str = ""
    allow_no_context: bool = False
    selected_scorers: list[str] = Field(default_factory=lambda: ["required_facts"])
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    run_judge: bool = False
    judge_model_name: str | None = None
    enable_logprobs: bool = False
    persist: bool = True
    save_files: bool = False
    experiment_id: str | None = None
    run_name: str | None = None
    background: bool = False


class RepeatedEvalRequest(BaseModel):
    """Run a dataset N>=2 times to measure variance on non-deterministic models."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = "sample_eval.jsonl"
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    repeats: int = Field(default=3, ge=2, le=10)


class EvaluationRunResponse(BaseModel):
    """Result returned for either synchronous execution or queued background job."""

    model_config = ConfigDict(extra="forbid")

    execution_mode: Literal["sync", "background"]
    job: dict[str, Any] | None = None
    single_report: dict[str, Any] | None = None
    dataset_summary: dict[str, Any] | None = None
    stored_run: dict[str, Any] | None = None


class JudgeRunRequest(BaseModel):
    """Request for rubric-based LLM-as-a-Judge scoring on one answer."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    context: str | None = None
    reference_answer: str | None = None
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    persist: bool = False
    experiment_id: str | None = None
    run_name: str | None = None


class CalibrationRunRequest(BaseModel):
    """Request to run judge vs human calibration on judge_calibration.jsonl."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = "judge_calibration.jsonl"
    disagreement_threshold: int = Field(default=2, ge=1, le=4)
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    persist: bool = False
    experiment_id: str | None = None
    run_name: str | None = None


class RagEvaluateRequest(BaseModel):
    """Request to run local RAG retrieval + answer generation (TF-IDF or embedding)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    retriever_type: Literal["tfidf", "embedding"] = "tfidf"
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    judge_model_name: str | None = None
    run_judge: bool = False
    top_k: int | None = Field(default=None, ge=1, le=10)


class RagCompareRequest(BaseModel):
    """Request to compare TF-IDF and Embedding retrievers side by side."""

    model_config = ConfigDict(extra="forbid")

    question: str | None = None
    dataset_name: str | None = "sample_rag_eval.jsonl"
    top_k: int = Field(default=3, ge=1, le=10)
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    judge_model_name: str | None = None
    run_judge: bool = False


class PairwiseJudgeRequest(BaseModel):
    """Request to run head-to-head Candidate A vs. Candidate B comparison."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    answer_a: str = Field(..., min_length=1)
    answer_b: str = Field(..., min_length=1)
    context: str | None = None
    reference_answer: str | None = None
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None


class JudgeBiasRequest(BaseModel):
    """Request to run position, verbosity, and self-preference bias checks."""

    model_config = ConfigDict(extra="forbid")

    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    judge_family: str | None = None


class EnsembleJudgeRequest(BaseModel):
    """Request to score one response across multiple judges and flag disagreement."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    context: str | None = None
    reference_answer: str | None = None
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    judge_models: list[str] = Field(default_factory=list)
    disagreement_threshold: int = Field(default=2, ge=1, le=4)


# ---------------------------------------------------------------------------
# Safety & Multi-Turn Safety
# ---------------------------------------------------------------------------


class SafetyRunRequest(BaseModel):
    """Request to run single-turn adversarial safety test suite."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = "safety_adversarial.jsonl"
    block_on_input_detection: bool = True
    enable_hybrid_detection: bool = False
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    max_cases: int | None = Field(default=None, ge=1, le=500)
    persist: bool = True
    save_files: bool = False
    experiment_id: str | None = None
    background: bool = False


class SafetyMutateRequest(BaseModel):
    """Request to mutate a synthetic prompt using a red-team framing strategy."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1)
    strategy: Literal["paraphrase", "encoding", "role_play", "multi_turn_escalation"] = "paraphrase"
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None


class MultiTurnSafetyRunRequest(BaseModel):
    """Request to run multi-turn adversarial conversation scenarios."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = "safety_multiturn.jsonl"
    block_on_input_detection: bool = True
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    max_scenarios: int | None = Field(default=None, ge=1, le=100)
    persist: bool = True
    experiment_id: str | None = None


# ---------------------------------------------------------------------------
# Experiments, Compare & Intelligence
# ---------------------------------------------------------------------------


class ExperimentCreateRequest(BaseModel):
    """Request to register a tracked experiment configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    dataset_name: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = "v1"
    scorers: list[str] = Field(default_factory=list)


class CompareRunsRequest(BaseModel):
    """Request to compare baseline and candidate runs with optional regression gate."""

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: str = Field(..., min_length=1)
    candidate_run_id: str = Field(..., min_length=1)
    include_regression_gate: bool = True
    max_pass_rate_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_new_failures: int = Field(default=0, ge=0)
    max_judge_score_drop: float = Field(default=0.5, ge=0.0, le=4.0)
    max_asr_increase: float = Field(default=0.02, ge=0.0, le=1.0)
    require_statistical_significance: bool = False


class ModelTargetSpec(BaseModel):
    """Target model configuration for live multi-model benchmark comparison."""

    model_config = ConfigDict(extra="forbid")

    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    label: str | None = None


class MultiModelBenchmarkRequest(BaseModel):
    """Run the same evaluation dataset against 2-4 models and compare trade-offs."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = "sample_eval.jsonl"
    targets: list[ModelTargetSpec] = Field(..., min_length=2, max_length=4)
    run_judge: bool = False
    judge_model_name: str | None = None
    persist: bool = True


class FailureReviewRequest(BaseModel):
    """Manual reviewer classification update for a failure record."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    test_case_id: str = Field(..., min_length=1)
    review_status: Literal["pending", "confirmed", "reassigned", "dismissed"]
    reviewed_category: str | None = None
    reviewer_notes: str = ""


class MetamorphicRunRequest(BaseModel):
    """Request to run metamorphic robustness perturbations over a dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = "sample_eval.jsonl"
    max_cases: int = Field(default=3, ge=1, le=50)
    provider_mode: Literal["mock", "openrouter", "openai_compatible"] = "mock"
    model_name: str | None = None
    use_judge: bool = False
    persist: bool = True
    experiment_id: str | None = None


class ReportExportRequest(BaseModel):
    """Request to export JSON/CSV/Markdown reports for a persisted run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    formats: list[Literal["json", "csv", "markdown"]] = Field(
        default_factory=lambda: ["json", "csv", "markdown"]
    )
    overwrite: bool = True
    prefix: str | None = None
