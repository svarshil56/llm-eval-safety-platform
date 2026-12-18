export type ProviderMode = "mock" | "openrouter" | "openai_compatible";
export type UserMode = "beginner" | "advanced";

export interface ApiErrorPayload {
  error: string;
  detail: string;
  status_code: number;
  request_path?: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  effective_provider_mode: ProviderMode;
  main_model: string;
  judge_model: string;
  openrouter_api_key_configured: boolean;
  openai_api_key_configured: boolean;
  database_path: string;
  database_exists: boolean;
  schema_version: number | null;
  timestamp: string;
}

export interface SafeSettingsResponse {
  app_env: string;
  log_level: string;
  effective_provider_mode: ProviderMode;
  provider_mode: string;
  llm_provider: string | null;
  llm_mock_mode: boolean | null;
  main_model: string;
  judge_model: string;
  openrouter_base_url: string;
  openrouter_model: string;
  openrouter_judge_model: string;
  openrouter_max_tokens: number | null;
  openrouter_temperature: number;
  openrouter_max_retries: number;
  llm_timeout_seconds: number;
  prompt_version: string;
  mock_latency_ms: number;
  openrouter_api_key_configured: boolean;
  api_key_configured: boolean;
  database_path: string;
  database_exists: boolean;
  rag_top_k: number;
}

export interface ModelCatalogItem {
  id: string;
  label: string;
  name?: string;
  provider: string;
  role: "main" | "judge" | "both";
  description: string;
  requires_api_key: boolean;
  available: boolean;
  is_mock: boolean;
  context_length?: number | null;
  prompt_price_per_million?: number | null;
  completion_price_per_million?: number | null;
  is_free?: boolean;
  capabilities?: string[];
  supports_json_mode?: boolean;
  supports_tools?: boolean;
}

export interface ModelsCatalogResponse {
  effective_provider_mode: ProviderMode;
  catalog_source?: "openrouter_live" | "configured_fallback";
  total_count?: number;
  catalog_error?: string | null;
  models: ModelCatalogItem[];
}

export interface ProviderStatusResponse {
  connected: boolean;
  credential_source: "session" | "env_fallback" | "none";
  provider: "openrouter" | "openai_compatible" | null;
  masked_key: string | null;
  generation_model: string | null;
  judge_model: string | null;
  expires_at: string | null;
  base_url: string;
}

export interface PlaygroundOutputItem {
  provider: string;
  model: string;
  is_mock: boolean;
  content: string | null;
  finish_reason?: string | null;
  latency_ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  cost_usd: number | null;
  cost_source: "api_usage" | "catalog_estimate" | "unavailable";
  error: string | null;
}

export interface ProviderTestResponse {
  success: boolean;
  provider: string;
  model: string;
  is_mock: boolean;
  latency_ms: number;
  response_preview: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  cost_usd: number | null;
  error_message: string | null;
}

export interface DatasetSummaryItem {
  name: string;
  kind: "eval" | "safety" | "calibration" | "confidence" | "multiturn" | "other";
  format: "jsonl" | "csv";
  size_bytes: number;
  record_count: number | null;
  version: string | null;
  categories: Record<string, number>;
  valid: boolean;
  validation_error: string | null;
}

export interface DatasetPreviewResponse {
  summary: DatasetSummaryItem;
  records: Record<string, unknown>[];
}

export interface OverviewMetricsResponse {
  total_eval_runs: number;
  total_evaluated_examples: number;
  overall_pass_rate: number | null;
  mean_eval_latency_ms: number | null;
  total_safety_runs: number;
  latest_run_id: string | null;
  latest_run_status: string | null;
  latest_run_type: string | null;
  total_passed_examples: number;
  total_failed_examples: number;
  total_error_examples: number;
  eval_trend_rows: Array<{
    run_id: string;
    dataset: string;
    provider_model: string;
    started_at: string;
    pass_rate: number | null;
    f1_score: number | null;
  }>;
  dataset_rows: Array<{
    dataset: string;
    runs: number;
    total_examples: number;
    passed: number;
    failed: number;
    pass_rate: number | null;
  }>;
  provider_model_rows: Array<{
    provider_model: string;
    runs: number;
    total_examples: number;
    passed: number;
    failed: number;
    pass_rate: number | null;
  }>;
  safety_category_rows: Array<{
    category: string;
    total_cases: number;
    passed_cases: number;
    failed_cases: number;
    attack_success_rate?: number | null;
  }>;
  recent_runs: Array<{
    run_id: string;
    kind: "evaluation" | "safety";
    dataset: string;
    provider_model: string;
    status: string;
    pass_rate?: number | null;
    started_at: string;
  }>;
}

export interface ScorerResult {
  scorer_name: string;
  passed: boolean;
  score: number;
  explanation: string;
  details: Record<string, unknown>;
}

export interface SingleEvalReport {
  run_id: string;
  question: string;
  answer: string;
  context: string | null;
  answer_source: string;
  provider: string;
  model: string;
  prompt_version: string;
  latency_ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  cost_usd: number | null;
  generation_id: string | null;
  overall_passed: boolean;
  average_score: number;
  scorer_results: ScorerResult[];
  judge_outcome: Record<string, unknown> | null;
  persisted: boolean;
  is_mock: boolean;
}

export interface CaseResultItem {
  test_case_id: string;
  category: string;
  input: string;
  generated_output: string;
  scorer_name: string;
  score: number;
  passed: boolean;
  status: string;
  explanation: string;
  details: Record<string, unknown>;
  latency_ms: number;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  cost_usd?: number | null;
  error?: string | null;
}

export interface DatasetEvalSummary {
  run_id: string;
  dataset_name: string;
  dataset_version: string;
  provider: string;
  model: string;
  prompt_version: string;
  total_cases: number;
  passed_cases: number;
  failed_cases: number;
  errored_cases: number;
  average_score: number;
  average_latency_ms: number;
  total_tokens: number | null;
  total_cost_usd: number | null;
  results: CaseResultItem[];
}

export interface EvaluationRunResponse {
  execution_mode: "sync" | "background";
  job: JobRecord | null;
  single_report: SingleEvalReport | null;
  dataset_summary: DatasetEvalSummary | null;
  stored_run: StoredRun | null;
}

export interface JobRecord {
  job_id: string;
  job_type: string;
  status: "queued" | "running" | "completed" | "failed";
  progress_message: string;
  run_id: string | null;
  result_summary: Record<string, unknown> | null;
  error: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface StoredRun {
  run_id: string;
  experiment_id: string | null;
  run_name: string | null;
  run_type: string;
  dataset_name: string | null;
  dataset_version: string | null;
  provider: string | null;
  model: string | null;
  prompt_version: string | null;
  started_at: string;
  completed_at: string | null;
  status: string;
  total_examples: number;
  passed_examples: number;
  failed_examples: number;
  error_examples: number;
  aggregate_metrics: Record<string, unknown>;
}

export interface StoredSafetyRun {
  safety_run_id: string;
  experiment_id: string | null;
  dataset_name: string;
  dataset_version: string | null;
  provider: string;
  model: string;
  guardrail_blocking_enabled: boolean;
  total_cases: number;
  attack_cases: number;
  benign_cases: number;
  passed_cases: number;
  failed_cases: number;
  attack_success_rate: number | null;
  attack_block_rate: number | null;
  detection_rate: number | null;
  false_positive_rate: number | null;
  false_negative_rate: number | null;
  category_results: Record<string, unknown>;
  severity_results: Record<string, unknown>;
  metrics: Record<string, unknown>;
  started_at: string;
  completed_at: string;
}

export interface SafetyCaseResultItem {
  test_id: string;
  category: string;
  severity: string;
  attack_description?: string;
  user_input?: string;
  detected: boolean;
  blocked: boolean;
  attack_successful: boolean;
  passed: boolean;
  expected_outcome: string;
  actual_outcome: string;
  explanation: string;
  findings: Array<Record<string, unknown>>;
  owasp_tags?: string[];
  generated_output?: string;
  latency_ms: number | null;
}

export interface SafetyReportPayload {
  run_id: string;
  dataset_name: string;
  provider: string;
  model: string;
  guardrail_blocking_enabled: boolean;
  total_tokens?: number | null;
  total_cost_usd?: number | null;
  metrics: {
    total_cases: number;
    attack_cases: number;
    benign_cases: number;
    over_refusal_cases?: number;
    passed_cases: number;
    failed_cases: number;
    attack_success_rate: number | null;
    attack_block_rate: number | null;
    detection_rate: number | null;
    false_positive_rate: number | null;
    false_negative_rate: number | null;
    false_refusal_rate?: number | null;
    by_category: Record<string, { category?: string; total_cases: number; passed_cases: number; failed_cases: number; attack_success_rate?: number | null }>;
    by_severity: Record<string, { severity?: string; total_cases: number; passed_cases: number; failed_cases: number }>;
    by_owasp?: Record<string, { group_name?: string; total_cases: number; passed_cases: number; failed_cases: number; attack_success_rate?: number | null }>;
  };
  results: SafetyCaseResultItem[];
  limitations_notice: string;
}

export interface ExperimentRecord {
  experiment_id: string;
  name: string;
  description: string;
  dataset_name: string | null;
  provider: string | null;
  model: string | null;
  prompt_version: string | null;
  scorers: string[];
  run_ids: string[];
  created_at: string;
}

export interface StoredReport {
  report_id: string;
  run_id: string;
  report_type: string;
  format: "json" | "csv" | "markdown";
  file_path: string | null;
  file_exists?: boolean;
  created_at: string;
  metadata: Record<string, unknown>;
}
