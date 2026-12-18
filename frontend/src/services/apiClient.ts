import type {
  ApiErrorPayload,
  DatasetPreviewResponse,
  DatasetSummaryItem,
  EvaluationRunResponse,
  ExperimentRecord,
  HealthResponse,
  JobRecord,
  ModelsCatalogResponse,
  OverviewMetricsResponse,
  PlaygroundOutputItem,
  ProviderMode,
  ProviderStatusResponse,
  ProviderTestResponse,
  SafeSettingsResponse,
  SafetyReportPayload,
  StoredReport,
  StoredRun,
  StoredSafetyRun,
} from "@/types/api";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status = 500, code = "api_error") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let payload: ApiErrorPayload | null = null;
    try {
      payload = (await response.json()) as ApiErrorPayload;
    } catch {
      payload = null;
    }
    throw new ApiError(
      payload?.detail || response.statusText || "Request failed",
      response.status,
      payload?.error || "http_error"
    );
  }
  return (await response.json()) as T;
}

export const apiClient = {
  getHealth: () => request<HealthResponse>("/api/health"),
  getSettings: () => request<SafeSettingsResponse>("/api/settings"),
  getProviderStatus: () => request<ProviderStatusResponse>("/api/providers/status"),
  connectProvider: (payload: {
    provider: "openrouter" | "openai_compatible";
    api_key: string;
    generation_model?: string;
    judge_model?: string;
    verify_connection?: boolean;
  }) =>
    request<ProviderStatusResponse>("/api/providers/connect", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateSelectedModels: (payload: { generation_model?: string; judge_model?: string }) =>
    request<ProviderStatusResponse>("/api/providers/models/select", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  disconnectProvider: () =>
    request<ProviderStatusResponse>("/api/providers/disconnect", { method: "POST" }),
  getModels: (refresh = false) =>
    request<ModelsCatalogResponse>(`/api/providers/models${refresh ? "?refresh=true" : ""}`),
  testProvider: (payload: {
    provider_mode: ProviderMode;
    role?: "main" | "judge";
    model_name?: string;
    api_key_override?: string;
    prompt?: string;
  }) =>
    request<ProviderTestResponse>("/api/providers/test", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  playgroundGenerate: (payload: Record<string, unknown>) =>
    request<PlaygroundOutputItem>("/api/playground/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  playgroundCompare: (payload: Record<string, unknown>) =>
    request<{ prompt: string; left: PlaygroundOutputItem; right: PlaygroundOutputItem }>(
      "/api/playground/compare",
      { method: "POST", body: JSON.stringify(payload) }
    ),

  getDashboardSummary: () => request<OverviewMetricsResponse>("/api/dashboard/summary"),

  listDatasets: () => request<{ datasets: DatasetSummaryItem[] }>("/api/datasets"),
  previewDataset: (name: string, limit = 50) =>
    request<DatasetPreviewResponse>(`/api/datasets/${encodeURIComponent(name)}?limit=${limit}`),
  uploadDataset: (file: File, kind: "eval" | "safety" = "eval", overwrite = true) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<DatasetPreviewResponse>(
      `/api/datasets?dataset_kind=${kind}&overwrite=${overwrite}`,
      { method: "POST", body: formData }
    );
  },
  deleteDataset: (name: string) =>
    request<{ deleted: boolean; name: string }>(`/api/datasets/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),

  listScorers: () => request<{ scorers: string[] }>("/api/scorers"),
  runEvaluation: (payload: Record<string, unknown>) =>
    request<EvaluationRunResponse>("/api/evaluations/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runRepeatedEvaluation: (payload: {
    dataset_name: string;
    provider_mode: ProviderMode;
    model_name?: string;
    repeats: number;
  }) =>
    request<{ repeated_summary: Record<string, unknown> }>("/api/evaluations/repeated", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getJobStatus: (jobId: string) => request<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`),

  runRagEvaluate: (payload: {
    question: string;
    retriever_type?: "tfidf" | "embedding";
    provider_mode: ProviderMode;
    model_name?: string;
    judge_model_name?: string;
    run_judge?: boolean;
    top_k?: number;
  }) =>
    request<Record<string, unknown>>("/api/rag/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compareRagRetrievers: (payload: {
    question?: string;
    dataset_name?: string;
    top_k?: number;
    provider_mode: ProviderMode;
    model_name?: string;
    judge_model_name?: string;
    run_judge?: boolean;
  }) =>
    request<{ comparison: Record<string, unknown> }>("/api/rag/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runJudge: (payload: Record<string, unknown>) =>
    request<{ outcome: Record<string, unknown>; is_failure: boolean; stored_run: StoredRun | null }>(
      "/api/judgments/run",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  getJudgeRubric: () => request<Record<string, unknown>>("/api/judgments/rubric"),
  runCalibration: (payload: Record<string, unknown>) =>
    request<{ report: Record<string, unknown>; stored_run: StoredRun | null }>(
      "/api/judgments/calibrate",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  runPairwiseJudge: (payload: Record<string, unknown>) =>
    request<{ outcome: Record<string, unknown>; is_failure: boolean }>(
      "/api/judgments/pairwise",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  runJudgeBias: (payload: Record<string, unknown>) =>
    request<{ report: Record<string, unknown> }>(
      "/api/judgments/bias",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  runEnsembleJudge: (payload: Record<string, unknown>) =>
    request<{ result: Record<string, unknown> }>(
      "/api/judgments/ensemble",
      { method: "POST", body: JSON.stringify(payload) }
    ),

  runSafety: (payload: Record<string, unknown>) =>
    request<{
      execution_mode: "sync" | "background";
      job?: JobRecord;
      report?: SafetyReportPayload;
      stored_run?: StoredSafetyRun | null;
    }>("/api/safety/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runMultiTurnSafety: (payload: Record<string, unknown>) =>
    request<{ report: Record<string, unknown>; stored_run: Record<string, unknown> | null }>(
      "/api/safety/multiturn/run",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  listMultiTurnSafetyRuns: () =>
    request<{ runs: Array<Record<string, unknown>> }>("/api/safety/multiturn/runs"),
  mutateSafetyPrompt: (payload: Record<string, unknown>) =>
    request<{ mutation: Record<string, unknown> }>("/api/safety/mutate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listExperiments: () => request<{ experiments: ExperimentRecord[] }>("/api/experiments"),
  getExperimentDetail: (experimentId: string) =>
    request<{
      experiment: ExperimentRecord;
      evaluation_runs: StoredRun[];
      safety_runs: StoredSafetyRun[];
    }>(`/api/experiments/${encodeURIComponent(experimentId)}`),
  createExperiment: (payload: Record<string, unknown>) =>
    request<{ experiment: ExperimentRecord }>("/api/experiments", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listRuns: (params?: {
    kind?: "all" | "evaluation" | "safety";
    dataset?: string;
    model?: string;
    provider?: string;
    status?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.kind) qs.set("kind", params.kind);
    if (params?.dataset) qs.set("dataset", params.dataset);
    if (params?.model) qs.set("model", params.model);
    if (params?.provider) qs.set("provider", params.provider);
    if (params?.status) qs.set("status", params.status);
    return request<{
      evaluation_runs: StoredRun[];
      safety_runs: StoredSafetyRun[];
      exportable_options: Array<{ run_id: string; label: string }>;
    }>(`/api/runs?${qs.toString()}`);
  },
  getRunDetail: (runId: string) =>
    request<{
      kind: "evaluation" | "safety";
      run: Record<string, unknown>;
      results: Array<Record<string, unknown>>;
    }>(`/api/runs/${encodeURIComponent(runId)}`),

  compareRuns: (payload: Record<string, unknown>) =>
    request<{
      comparison: Record<string, unknown>;
      regression: Record<string, unknown> | null;
    }>("/api/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  compareModels: (payload: Record<string, unknown>) =>
    request<{
      dataset_name: string;
      entries: Array<Record<string, unknown>>;
      tradeoff_notes: string[];
      pairwise_comparison: Record<string, unknown> | null;
    }>("/api/compare/models", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  analyzeFailures: (runId?: string) =>
    request<Record<string, unknown>>(
      `/api/intelligence/failures${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`
    ),
  submitFailureReview: (payload: Record<string, unknown>) =>
    request<{ review: Record<string, unknown> }>("/api/intelligence/failures/review", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runMetamorphic: (payload: Record<string, unknown>) =>
    request<{ report: Record<string, unknown>; stored_run: Record<string, unknown> | null }>(
      "/api/intelligence/metamorphic",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  listMetamorphicRuns: () =>
    request<{ runs: Array<Record<string, unknown>> }>("/api/intelligence/metamorphic"),
  getConfidenceCalibration: (params?: { runId?: string; datasetName?: string; numBins?: number }) => {
    const qs = new URLSearchParams();
    if (params?.runId) qs.set("run_id", params.runId);
    if (params?.datasetName) qs.set("dataset_name", params.datasetName);
    if (params?.numBins) qs.set("num_bins", String(params.numBins));
    return request<Record<string, unknown>>(`/api/intelligence/confidence?${qs.toString()}`);
  },

  listReports: (runId?: string) =>
    request<{ reports: StoredReport[] }>(
      `/api/reports${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`
    ),
  exportReports: (payload: {
    run_id: string;
    formats: Array<"json" | "csv" | "markdown">;
    overwrite?: boolean;
  }) =>
    request<{ reports: StoredReport[] }>("/api/reports/export", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getReportDetail: (reportId: string) =>
    request<{ report: StoredReport; content: string | null; read_error: string | null }>(
      `/api/reports/${encodeURIComponent(reportId)}`
    ),
  getReportDownloadUrl: (reportId: string) =>
    `/api/reports/${encodeURIComponent(reportId)}/download`,
};
