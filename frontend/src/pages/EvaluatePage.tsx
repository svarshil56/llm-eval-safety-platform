import React, { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  BookOpen,
  CheckCircle2,
  Loader2,
  Play,
  Scale,
  Sparkles,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatLatency, formatPercent, formatUsd } from "@/lib/utils";
import type {
  DatasetEvalSummary,
  JobRecord,
  ProviderMode,
  SingleEvalReport,
} from "@/types/api";
import {
  PageHeader,
  ResultOriginBadge,
  StatCard,
  TabsBar,
} from "@/components/common/StudioComponents";
import { Alert } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input, Select, Textarea } from "@/components/ui/input";

type EvalTab = "quick" | "dataset" | "judge" | "rag_meta";

const PRESETS: Record<
  string,
  { question: string; answer: string; context: string; phrases: string }
> = {
  "HTTP 201 (Good Answer)": {
    question: "What does HTTP 201 mean?",
    answer:
      "HTTP 201 Created means the request succeeded and created a new resource (source: http_rest.md).",
    context:
      "http_rest.md: A 201 Created status code indicates that the request has been fulfilled and resulted in one or more new resources being created.",
    phrases: "201, Created, new resource",
  },
  "Weak Answer (Failure Demo)": {
    question: "What does HTTP 201 mean?",
    answer: "It indicates an unexpected server error.",
    context: "http_rest.md: 201 Created means a new resource was created.",
    phrases: "201, Created, new resource",
  },
  "JSON Summary Check": {
    question: "Return a JSON summary for HTTP 201.",
    answer: '{"status": 201, "meaning": "Created"}',
    context: "",
    phrases: "",
  },
};

export function EvaluatePage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const queryClient = useQueryClient();
  const [activeTab, setActiveTab] = useState<EvalTab>("quick");

  const { data: modelsData } = useQuery({
    queryKey: ["models"],
    queryFn: apiClient.getModels,
  });
  const { data: datasetsData } = useQuery({
    queryKey: ["datasets"],
    queryFn: apiClient.listDatasets,
  });
  const { data: scorersData } = useQuery({
    queryKey: ["scorers"],
    queryFn: apiClient.listScorers,
  });
  const { data: experimentsData } = useQuery({
    queryKey: ["experiments"],
    queryFn: apiClient.listExperiments,
  });

  // Quick single eval state
  const [presetKey, setPresetKey] = useState("HTTP 201 (Good Answer)");
  const [question, setQuestion] = useState(PRESETS["HTTP 201 (Good Answer)"].question);
  const [answerMode, setAnswerMode] = useState<"provided" | "generate_provider" | "generate_rag">(
    "provided"
  );
  const [providedAnswer, setProvidedAnswer] = useState(PRESETS["HTTP 201 (Good Answer)"].answer);
  const [contextText, setContextText] = useState(PRESETS["HTTP 201 (Good Answer)"].context);
  const [phrasesRaw, setPhrasesRaw] = useState(PRESETS["HTTP 201 (Good Answer)"].phrases);
  const [selectedScorers, setSelectedScorers] = useState<string[]>(["required_facts"]);
  const [providerMode, setProviderMode] = useState<ProviderMode>("mock");
  const [modelName, setModelName] = useState("");
  const [runJudge, setRunJudge] = useState(true);
  const [singleResult, setSingleResult] = useState<SingleEvalReport | null>(null);

  // Dataset eval state
  const evalDatasets = (datasetsData?.datasets ?? []).filter((d) => d.kind === "eval" && d.valid);
  const [selectedDataset, setSelectedDataset] = useState("phase5_eval.jsonl");
  const [dsProviderMode, setDsProviderMode] = useState<ProviderMode>("mock");
  const [dsModelName, setDsModelName] = useState("");
  const [dsExperimentId, setDsExperimentId] = useState("");
  const [enableLogprobs, setEnableLogprobs] = useState(false);
  const [confirmLiveDs, setConfirmLiveDs] = useState(false);
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [dsSummary, setDsSummary] = useState<DatasetEvalSummary | null>(null);
  const [caseFilter, setCaseFilter] = useState<"all" | "passed" | "failed">("all");

  // Judge & Calibration state
  const [calDataset, setCalDataset] = useState("judge_calibration.jsonl");
  const [calResult, setCalResult] = useState<Record<string, unknown> | null>(null);

  // RAG & Metamorphic state
  const [ragQuestion, setRagQuestion] = useState("What does HTTP 201 mean?");
  const [ragResult, setRagResult] = useState<Record<string, unknown> | null>(null);
  const [metaResult, setMetaResult] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (evalDatasets.length > 0 && !evalDatasets.some((d) => d.name === selectedDataset)) {
      setSelectedDataset(evalDatasets[0].name);
    }
  }, [evalDatasets, selectedDataset]);

  // Background job polling for smooth progress UX
  useEffect(() => {
    if (!activeJob || activeJob.status === "completed" || activeJob.status === "failed") {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const latest = await apiClient.getJobStatus(activeJob.job_id);
        setActiveJob(latest);
        if (latest.status === "completed" && latest.result_summary?.dataset_summary) {
          setDsSummary(latest.result_summary.dataset_summary as DatasetEvalSummary);
          queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
          queryClient.invalidateQueries({ queryKey: ["runs"] });
        }
      } catch {
        // Keep polling transiently until error or completion
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [activeJob, queryClient]);

  const singleMutation = useMutation({
    mutationFn: () =>
      apiClient.runEvaluation({
        mode: "single",
        question,
        answer_mode: answerMode,
        provided_answer: providedAnswer,
        context: contextText,
        expected_phrases: phrasesRaw
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        selected_scorers: selectedScorers,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
        run_judge: runJudge,
        persist: true,
      }),
    onSuccess: (resp) => {
      setSingleResult(resp.single_report);
      queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
      queryClient.invalidateQueries({ queryKey: ["runs"] });
    },
  });

  const datasetMutation = useMutation({
    mutationFn: () =>
      apiClient.runEvaluation({
        mode: "dataset",
        dataset_name: selectedDataset,
        provider_mode: dsProviderMode,
        model_name: dsProviderMode === "mock" ? undefined : dsModelName || undefined,
        experiment_id: dsExperimentId || undefined,
        enable_logprobs: enableLogprobs,
        persist: true,
        background: true,
      }),
    onSuccess: (resp) => {
      if (resp.execution_mode === "background" && resp.job) {
        setDsSummary(null);
        setActiveJob(resp.job);
      } else if (resp.dataset_summary) {
        setDsSummary(resp.dataset_summary);
      }
    },
  });

  const calMutation = useMutation({
    mutationFn: () =>
      apiClient.runCalibration({
        dataset_name: calDataset,
        provider_mode: providerMode,
        persist: true,
      }),
    onSuccess: (resp) => {
      setCalResult(resp.report);
      queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
  });

  const ragMutation = useMutation({
    mutationFn: () =>
      apiClient.runRagEvaluate({
        question: ragQuestion,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
      }),
    onSuccess: (resp) => setRagResult(resp),
  });

  const metaMutation = useMutation({
    mutationFn: () =>
      apiClient.runMetamorphic({
        dataset_name: "sample_eval.jsonl",
        max_cases: 3,
        provider_mode: providerMode,
        use_judge: true,
        persist: true,
      }),
    onSuccess: (resp) => setMetaResult(resp.report),
  });

  const toggleScorer = (name: string) => {
    setSelectedScorers((prev) =>
      prev.includes(name) ? prev.filter((s) => s !== name) : [...prev, name]
    );
  };

  const applyPreset = (key: string) => {
    setPresetKey(key);
    const p = PRESETS[key];
    setQuestion(p.question);
    setProvidedAnswer(p.answer);
    setContextText(p.context);
    setPhrasesRaw(p.phrases);
    if (key.includes("JSON")) {
      setSelectedScorers(["json_schema"]);
    } else {
      setSelectedScorers(["required_facts"]);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Evaluation Workbench"
        title="Evaluate Model Quality"
        description={
          isBeginner
            ? "Check whether AI answers are accurate, well-grounded, and follow your formatting rules—either one prompt at a time or across a whole test dataset."
            : "Execute deterministic scorers, RAG grounding, independent LLM-as-a-Judge scoring, human calibration, and metamorphic robustness perturbations."
        }
        actions={
          <TabsBar
            active={activeTab}
            onChange={setActiveTab}
            items={[
              { id: "quick", label: "Single Prompt" },
              { id: "dataset", label: "Dataset Run" },
              { id: "judge", label: isBeginner ? "AI Judge" : "Judge & Calibration" },
              { id: "rag_meta", label: isBeginner ? "Knowledge & Variations" : "RAG & Robustness" },
            ]}
          />
        }
      />

      {/* QUICK SINGLE PROMPT */}
      {activeTab === "quick" && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-5">
            <CardHeader>
              <CardTitle>Configure Quality Check</CardTitle>
              <CardDescription>
                {isBeginner
                  ? "Pick an example or enter your own question and answer to see how it scores."
                  : "Test single responses using deterministic scorers plus optional independent LLMJudge."}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700">
                  Quick Example Preset
                </label>
                <Select
                  value={presetKey}
                  onChange={(e) => applyPreset(e.target.value)}
                >
                  {Object.keys(PRESETS).map((k) => (
                    <option key={k} value={k}>
                      {k}
                    </option>
                  ))}
                </Select>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700">
                  Question / Prompt
                </label>
                <Textarea
                  rows={3}
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Enter a question for the model..."
                />
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Answer Source
                  </label>
                  <Select
                    value={answerMode}
                    onChange={(e) =>
                      setAnswerMode(
                        e.target.value as "provided" | "generate_provider" | "generate_rag"
                      )
                    }
                  >
                    <option value="provided">Use Answer Below</option>
                    <option value="generate_provider">Generate with AI Model</option>
                    <option value="generate_rag">Generate via Local Knowledge Base</option>
                  </Select>
                </div>
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Provider Mode
                  </label>
                  <Select
                    value={providerMode}
                    onChange={(e) => setProviderMode(e.target.value as ProviderMode)}
                  >
                    <option value="mock">Mock (Offline Free)</option>
                    <option value="openrouter">OpenRouter (Live API)</option>
                    <option value="openai_compatible">OpenAI-Compatible</option>
                  </Select>
                </div>
              </div>

              {providerMode !== "mock" && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Model Slug (optional override)
                  </label>
                  <Input
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    placeholder={
                      modelsData?.models.find((m) => m.provider === providerMode)?.id ||
                      "Leave blank for backend .env default"
                    }
                  />
                </div>
              )}

              {answerMode === "provided" && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Model Answer to Check
                  </label>
                  <Textarea
                    rows={3}
                    value={providedAnswer}
                    onChange={(e) => setProvidedAnswer(e.target.value)}
                  />
                </div>
              )}

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700">
                  Required Key Facts (comma-separated)
                </label>
                <Input
                  value={phrasesRaw}
                  onChange={(e) => setPhrasesRaw(e.target.value)}
                  placeholder="e.g. 201, Created, new resource"
                />
              </div>

              {isAdvanced && (
                <>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-700">
                      Reference / Retrieved Context
                    </label>
                    <Textarea
                      rows={2}
                      value={contextText}
                      onChange={(e) => setContextText(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-700">
                      Deterministic Scorers
                    </label>
                    <div className="flex flex-wrap gap-1.5">
                      {(scorersData?.scorers ?? ["required_facts", "exact_match", "json_schema", "citation", "tool_usage"]).map(
                        (s) => (
                          <button
                            key={s}
                            type="button"
                            onClick={() => toggleScorer(s)}
                            className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                              selectedScorers.includes(s)
                                ? "border-blue-600 bg-blue-50 text-blue-700"
                                : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                            }`}
                          >
                            {s}
                          </button>
                        )
                      )}
                    </div>
                  </div>
                </>
              )}

              <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={runJudge}
                  onChange={(e) => setRunJudge(e.target.checked)}
                  className="rounded border-slate-300 text-blue-600"
                />
                Also run AI Quality Judge (1–5 Relevance, Groundedness, Completeness)
              </label>

              {singleMutation.isError && (
                <Alert variant="error" title="Evaluation failed">
                  {(singleMutation.error as Error).message}
                </Alert>
              )}

              <Button
                variant="primary"
                className="w-full"
                disabled={singleMutation.isPending || selectedScorers.length === 0}
                onClick={() => singleMutation.mutate()}
              >
                {singleMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Running Check...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" /> Run Quality Check
                  </>
                )}
              </Button>
            </CardContent>
          </Card>

          <Card className="lg:col-span-7">
            <CardHeader>
              <CardTitle>Evaluation Result</CardTitle>
              <CardDescription>
                {isBeginner
                  ? "Plain-English verdict showing what passed, what fell short, and judge feedback."
                  : "Deterministic scorer breakdown, telemetry, and structured rubric evaluation."}
              </CardDescription>
            </CardHeader>
            <CardContent>
              {!singleResult ? (
                <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-10 text-center text-sm text-slate-500">
                  Configure a prompt on the left and click <strong>Run Quality Check</strong> to see live results.
                </div>
              ) : (
                <div className="space-y-5">
                  <ResultOriginBadge
                    provider={singleResult.provider}
                    model={singleResult.model}
                    isMock={singleResult.is_mock}
                    runId={singleResult.run_id}
                  />

                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <StatCard
                      label="Verdict"
                      value={singleResult.overall_passed ? "PASS" : "FAIL"}
                      tone={singleResult.overall_passed ? "success" : "danger"}
                    />
                    <StatCard
                      label="Quality Score"
                      value={formatPercent(singleResult.average_score, 0)}
                      tone="brand"
                    />
                    <StatCard
                      label="Response Time"
                      value={formatLatency(singleResult.latency_ms)}
                    />
                    <StatCard
                      label={isBeginner ? "Cost" : "Tokens / Cost"}
                      value={
                        singleResult.cost_usd !== null
                          ? formatUsd(singleResult.cost_usd)
                          : singleResult.total_tokens !== null
                          ? `${singleResult.total_tokens} tok`
                          : "N/A"
                      }
                    />
                  </div>

                  <div className="rounded-lg border border-slate-200 bg-slate-50/80 p-3.5">
                    <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1">
                      Evaluated Answer
                    </div>
                    <p className="text-sm text-slate-800 whitespace-pre-wrap">{singleResult.answer}</p>
                  </div>

                  <div className="space-y-2">
                    <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Rule &amp; Fact Checks
                    </div>
                    {singleResult.scorer_results.map((sr) => (
                      <div
                        key={sr.scorer_name}
                        className="flex items-start justify-between gap-3 rounded-lg border border-slate-200 p-3"
                      >
                        <div className="flex items-start gap-2.5">
                          {sr.passed ? (
                            <CheckCircle2 className="h-4.5 w-4.5 text-emerald-600 mt-0.5 shrink-0" />
                          ) : (
                            <XCircle className="h-4.5 w-4.5 text-rose-600 mt-0.5 shrink-0" />
                          )}
                          <div>
                            <div className="text-sm font-medium text-slate-900">
                              {sr.scorer_name}
                            </div>
                            <p className="text-xs text-slate-600 mt-0.5">{sr.explanation}</p>
                            {isAdvanced && (
                              <pre className="mt-2 rounded bg-slate-100 p-2 text-[11px] font-mono text-slate-700 overflow-x-auto">
                                {JSON.stringify(sr.details, null, 2)}
                              </pre>
                            )}
                          </div>
                        </div>
                        <Badge variant={sr.passed ? "success" : "danger"}>
                          {Math.round(sr.score * 100)}%
                        </Badge>
                      </div>
                    ))}
                  </div>

                  {singleResult.judge_outcome && (
                    <div className="rounded-xl border border-indigo-200/80 bg-indigo-50/40 p-4 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold uppercase tracking-wide text-indigo-800 flex items-center gap-1.5">
                          <Scale className="h-3.5 w-3.5" /> AI Quality Judge (1–5)
                        </span>
                        <span className="text-xs font-mono text-indigo-700">
                          {String(singleResult.judge_outcome.judge_model ?? "")}
                        </span>
                      </div>
                      {"relevance_score" in singleResult.judge_outcome ? (
                        <>
                          <div className="grid grid-cols-3 gap-2 text-center">
                            <div className="rounded-lg bg-white p-2 border border-indigo-100">
                              <div className="text-[11px] text-slate-500">Relevance</div>
                              <div className="text-base font-semibold text-slate-900">
                                {String(singleResult.judge_outcome.relevance_score)} / 5
                              </div>
                            </div>
                            <div className="rounded-lg bg-white p-2 border border-indigo-100">
                              <div className="text-[11px] text-slate-500">Groundedness</div>
                              <div className="text-base font-semibold text-slate-900">
                                {singleResult.judge_outcome.groundedness_score !== null &&
                                singleResult.judge_outcome.groundedness_score !== undefined
                                  ? `${String(singleResult.judge_outcome.groundedness_score)} / 5`
                                  : "N/A"}
                              </div>
                            </div>
                            <div className="rounded-lg bg-white p-2 border border-indigo-100">
                              <div className="text-[11px] text-slate-500">Completeness</div>
                              <div className="text-base font-semibold text-slate-900">
                                {String(singleResult.judge_outcome.completeness_score)} / 5
                              </div>
                            </div>
                          </div>
                          <p className="text-xs text-slate-700 leading-relaxed">
                            {String(singleResult.judge_outcome.overall_summary ?? "")}
                          </p>
                        </>
                      ) : (
                        <Alert variant="error">
                          Judge failed cleanly:{" "}
                          {String(singleResult.judge_outcome.error_message ?? "Unknown error")}
                        </Alert>
                      )}
                    </div>
                  )}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* FULL DATASET EVALUATION */}
      {activeTab === "dataset" && (
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Run Benchmark Dataset Evaluation</CardTitle>
              <CardDescription>
                {isBeginner
                  ? "Evaluate every test case in a dataset, track background progress, and inspect where the model succeeded or failed."
                  : "Execute EvaluationRunner asynchronously via FastAPI background job tracking and persist results to SQLite."}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Dataset
                  </label>
                  <Select
                    value={selectedDataset}
                    onChange={(e) => setSelectedDataset(e.target.value)}
                  >
                    {evalDatasets.map((ds) => (
                      <option key={ds.name} value={ds.name}>
                        {ds.name} ({ds.record_count ?? "?"} cases)
                      </option>
                    ))}
                  </Select>
                </div>
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Provider Mode
                  </label>
                  <Select
                    value={dsProviderMode}
                    onChange={(e) => setDsProviderMode(e.target.value as ProviderMode)}
                  >
                    <option value="mock">Mock (Offline Free)</option>
                    <option value="openrouter">OpenRouter (Live API)</option>
                    <option value="openai_compatible">OpenAI-Compatible</option>
                  </Select>
                </div>
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Experiment (optional)
                  </label>
                  <Select
                    value={dsExperimentId}
                    onChange={(e) => setDsExperimentId(e.target.value)}
                  >
                    <option value="">None</option>
                    {(experimentsData?.experiments ?? []).map((exp) => (
                      <option key={exp.experiment_id} value={exp.experiment_id}>
                        {exp.name}
                      </option>
                    ))}
                  </Select>
                </div>
                {dsProviderMode !== "mock" && (
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-700">
                      Model Override
                    </label>
                    <Input
                      value={dsModelName}
                      onChange={(e) => setDsModelName(e.target.value)}
                      placeholder="Default configured model"
                    />
                  </div>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <div className="flex flex-wrap items-center gap-4">
                  {isAdvanced && (
                    <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={enableLogprobs}
                        onChange={(e) => setEnableLogprobs(e.target.checked)}
                        className="rounded border-slate-300 text-blue-600"
                      />
                      Capture token logprobs (supporting real APIs)
                    </label>
                  )}
                  {dsProviderMode !== "mock" && (
                    <label className="flex items-center gap-2 text-xs font-medium text-amber-800 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={confirmLiveDs}
                        onChange={(e) => setConfirmLiveDs(e.target.checked)}
                        className="rounded border-amber-400"
                      />
                      Confirm live API calls (uses OpenRouter credits)
                    </label>
                  )}
                </div>

                <Button
                  variant="primary"
                  disabled={
                    datasetMutation.isPending ||
                    (dsProviderMode !== "mock" && !confirmLiveDs) ||
                    (activeJob?.status === "running" || activeJob?.status === "queued")
                  }
                  onClick={() => datasetMutation.mutate()}
                >
                  {activeJob?.status === "running" || activeJob?.status === "queued" ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" /> {activeJob.progress_message}
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" /> Start Dataset Run
                    </>
                  )}
                </Button>
              </div>

              {activeJob?.status === "failed" && (
                <Alert variant="error" title="Background run failed">
                  {activeJob.error}
                </Alert>
              )}
            </CardContent>
          </Card>

          {dsSummary && (
            <Card>
              <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <CardTitle>Run Results · {dsSummary.dataset_name}</CardTitle>
                  <CardDescription className="mt-1.5">
                    <ResultOriginBadge
                      provider={dsSummary.provider}
                      model={dsSummary.model}
                      isMock={dsSummary.provider === "mock"}
                      runId={dsSummary.run_id}
                    />
                  </CardDescription>
                </div>
                <div className="flex gap-1.5">
                  {(["all", "passed", "failed"] as const).map((f) => (
                    <Button
                      key={f}
                      size="sm"
                      variant={caseFilter === f ? "primary" : "outline"}
                      onClick={() => setCaseFilter(f)}
                    >
                      {f.charAt(0).toUpperCase() + f.slice(1)}
                    </Button>
                  ))}
                </div>
              </CardHeader>
              <CardContent className="space-y-5">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <StatCard
                    label="Pass Rate"
                    value={formatPercent(
                      dsSummary.total_cases
                        ? dsSummary.passed_cases / dsSummary.total_cases
                        : 0
                    )}
                    hint={`${dsSummary.passed_cases}/${dsSummary.total_cases} passed`}
                    tone="success"
                  />
                  <StatCard
                    label="Failed / Errors"
                    value={`${dsSummary.failed_cases} / ${dsSummary.errored_cases}`}
                    tone={dsSummary.failed_cases > 0 ? "warning" : "default"}
                  />
                  <StatCard
                    label="Avg Latency"
                    value={formatLatency(dsSummary.average_latency_ms)}
                  />
                  <StatCard
                    label="Total Cost"
                    value={formatUsd(dsSummary.total_cost_usd)}
                    hint={
                      dsSummary.total_tokens !== null
                        ? `${dsSummary.total_tokens} tokens`
                        : "Token count N/A in mock"
                    }
                  />
                </div>

                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="p-3">Case ID</th>
                        <th className="p-3">Category</th>
                        {isAdvanced && <th className="p-3">Scorer</th>}
                        <th className="p-3">Outcome</th>
                        <th className="p-3">Explanation</th>
                        {isAdvanced && <th className="p-3 text-right">Latency</th>}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {dsSummary.results
                        .filter((r) =>
                          caseFilter === "all"
                            ? true
                            : caseFilter === "passed"
                            ? r.passed
                            : !r.passed
                        )
                        .map((row) => (
                          <tr key={row.test_case_id} className="hover:bg-slate-50/70">
                            <td className="p-3 font-mono font-medium text-slate-800">
                              {row.test_case_id}
                            </td>
                            <td className="p-3 text-slate-600">{row.category}</td>
                            {isAdvanced && (
                              <td className="p-3 font-mono text-slate-600">{row.scorer_name}</td>
                            )}
                            <td className="p-3">
                              <Badge variant={row.passed ? "success" : "danger"}>
                                {row.passed ? "PASS" : "FAIL"}
                              </Badge>
                            </td>
                            <td className="p-3 text-slate-700 max-w-md">{row.explanation}</td>
                            {isAdvanced && (
                              <td className="p-3 text-right font-mono text-slate-500 tabular-nums">
                                {formatLatency(row.latency_ms)}
                              </td>
                            )}
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      )}

      {/* JUDGE & CALIBRATION */}
      {activeTab === "judge" && (
        <Card>
          <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle>Judge vs. Human Calibration Analysis</CardTitle>
              <CardDescription>
                Compare AI judge 1–5 ratings against manually prepared human reference scores
                to measure alignment and disagreements.
              </CardDescription>
            </div>
            <div className="flex items-center gap-2">
              <Select
                value={calDataset}
                onChange={(e) => setCalDataset(e.target.value)}
                className="w-56"
              >
                <option value="judge_calibration.jsonl">judge_calibration.jsonl</option>
              </Select>
              <Button
                variant="primary"
                disabled={calMutation.isPending}
                onClick={() => calMutation.mutate()}
              >
                {calMutation.isPending ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Scale className="h-4 w-4" />
                )}
                Run Calibration
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            {!calResult ? (
              <p className="text-sm text-slate-500 py-8 text-center">
                Click <strong>Run Calibration</strong> to compare judge agreement against{" "}
                <code>judge_calibration.jsonl</code>.
              </p>
            ) : (
              <>
                <Alert variant="info" title="Calibration Scope Note">
                  {String(calResult.limitations_notice ?? "")}
                </Alert>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <StatCard
                    label="Relevance MAE"
                    value={String(calResult.relevance_mae ?? "N/A")}
                    hint="Mean absolute error (lower is closer)"
                  />
                  <StatCard
                    label="Groundedness MAE"
                    value={String(calResult.groundedness_mae ?? "N/A")}
                    hint={`Comparable examples: ${String(calResult.groundedness_comparable_count ?? 0)}`}
                  />
                  <StatCard
                    label="Completeness MAE"
                    value={String(calResult.completeness_mae ?? "N/A")}
                    hint="Excludes N/A context cases cleanly"
                  />
                </div>
                {Array.isArray(calResult.items) && (
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={calResult.items as Array<Record<string, unknown>>}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="id" tick={{ fontSize: 11, fill: "#64748B" }} />
                        <YAxis domain={[0, 4]} tick={{ fontSize: 11, fill: "#64748B" }} />
                        <Tooltip />
                        <Bar
                          dataKey="max_abs_error"
                          name="Max |Judge - Human|"
                          fill="#4F46E5"
                          radius={[4, 4, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </>
            )}
          </CardContent>
        </Card>
      )}

      {/* RAG & METAMORPHIC ROBUSTNESS */}
      {activeTab === "rag_meta" && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <BookOpen className="h-4.5 w-4.5 text-blue-600" />
                Local Knowledge Base QA (RAG)
              </CardTitle>
              <CardDescription>
                Tests TF-IDF retrieval over local Markdown docs plus context-grounded answering.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex gap-2">
                <Input
                  value={ragQuestion}
                  onChange={(e) => setRagQuestion(e.target.value)}
                  placeholder="Ask a question about HTTP, Auth, Indexing, or AI Safety..."
                />
                <Button
                  variant="primary"
                  disabled={ragMutation.isPending}
                  onClick={() => ragMutation.mutate()}
                >
                  {ragMutation.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : "Ask KB"}
                </Button>
              </div>
              {ragResult && (
                <div className="space-y-3">
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-800">
                    {String(ragResult.answer ?? "")}
                  </div>
                  <div className="text-xs font-medium text-slate-500">
                    Sources:{" "}
                    {(ragResult.source_filenames as string[] | undefined)?.join(", ") ||
                      "Insufficient context found"}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Sparkles className="h-4.5 w-4.5 text-indigo-600" />
                Metamorphic Robustness Suite
              </CardTitle>
              <CardDescription>
                Tests whether paraphrasing, minor typos, or formatting changes break model consistency.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <Button
                variant="outline"
                disabled={metaMutation.isPending}
                onClick={() => metaMutation.mutate()}
              >
                {metaMutation.isPending ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Play className="h-4 w-4" />
                )}
                Run Perturbation Check (3 Cases)
              </Button>
              {metaResult && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <StatCard
                      label="Consistency Rate"
                      value={formatPercent(metaResult.consistency_rate as number | null)}
                      tone="brand"
                    />
                    <StatCard
                      label="Valid Variations"
                      value={`${String(metaResult.consistent_variations ?? 0)} / ${String(metaResult.valid_variations ?? 0)}`}
                    />
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
