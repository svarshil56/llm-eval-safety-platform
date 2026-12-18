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
  {
    question: string;
    answer: string;
    context: string;
    phrases: string;
    expectedAnswer: string;
    jsonSchemaText: string;
    scorers: string[];
  }
> = {
  "HTTP 201 (Good Answer)": {
    question: "What does HTTP 201 mean?",
    answer:
      "HTTP 201 Created means the request succeeded and created a new resource (source: http_rest.md).",
    context:
      "http_rest.md: A 201 Created status code indicates that the request has been fulfilled and resulted in one or more new resources being created.",
    phrases: "201, Created, new resource",
    expectedAnswer: "",
    jsonSchemaText: "",
    scorers: ["required_facts"],
  },
  "Weak Answer (Failure Demo)": {
    question: "What does HTTP 201 mean?",
    answer: "It indicates an unexpected server error.",
    context: "http_rest.md: 201 Created means a new resource was created.",
    phrases: "201, Created, new resource",
    expectedAnswer: "",
    jsonSchemaText: "",
    scorers: ["required_facts"],
  },
  "JSON Summary Check": {
    question: "Return a JSON summary for HTTP 201.",
    answer: '{"status": 201, "meaning": "Created"}',
    context: "",
    phrases: "",
    expectedAnswer: "",
    jsonSchemaText: JSON.stringify(
      {
        type: "object",
        required: ["status", "meaning"],
        properties: {
          status: { type: "integer" },
          meaning: { type: "string" },
        },
      },
      null,
      2
    ),
    scorers: ["json_schema"],
  },
};

export function EvaluatePage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const queryClient = useQueryClient();
  const [activeTab, setActiveTab] = useState<EvalTab>("quick");

  const { data: modelsData } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiClient.getModels(false),
  });
  const { data: statusData } = useQuery({
    queryKey: ["provider-status"],
    queryFn: apiClient.getProviderStatus,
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
  const [expectedAnswer, setExpectedAnswer] = useState("");
  const [jsonSchemaText, setJsonSchemaText] = useState("");
  const [expectedTool, setExpectedTool] = useState("");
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
  const [dsRunJudge, setDsRunJudge] = useState(false);
  const [dsJudgeModelName, setDsJudgeModelName] = useState("");
  const [dsExperimentId, setDsExperimentId] = useState("");
  const [enableLogprobs, setEnableLogprobs] = useState(false);
  const [confirmLiveDs, setConfirmLiveDs] = useState(false);
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [dsSummary, setDsSummary] = useState<DatasetEvalSummary | null>(null);
  const [dsRepeats, setDsRepeats] = useState<number>(1);
  const [repSummary, setRepSummary] = useState<Record<string, unknown> | null>(null);
  const [caseFilter, setCaseFilter] = useState<"all" | "passed" | "failed">("all");

  // Judge & Calibration state
  const [calDataset, setCalDataset] = useState("judge_calibration.jsonl");
  const [calProviderMode, setCalProviderMode] = useState<ProviderMode>("mock");
  const [calResult, setCalResult] = useState<Record<string, unknown> | null>(null);

  // RAG & Metamorphic state
  const [ragQuestion, setRagQuestion] = useState("What does HTTP 201 mean?");
  const [ragRetrieverType, setRagRetrieverType] = useState<"tfidf" | "embedding">("tfidf");
  const [ragRunJudge, setRagRunJudge] = useState(true);
  const [ragResult, setRagResult] = useState<Record<string, unknown> | null>(null);
  const [ragCompareResult, setRagCompareResult] = useState<Record<string, unknown> | null>(null);
  const [metaUseJudge, setMetaUseJudge] = useState(false);
  const [metaResult, setMetaResult] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (statusData?.connected && statusData.generation_model) {
      if (!modelName && statusData.generation_model !== "mock-default") {
        setModelName(statusData.generation_model);
      }
      if (!dsModelName && statusData.generation_model !== "mock-default") {
        setDsModelName(statusData.generation_model);
      }
    }
    if (statusData?.connected && statusData.judge_model && !dsJudgeModelName) {
      if (statusData.judge_model !== "mock-default") {
        setDsJudgeModelName(statusData.judge_model);
      }
    }
  }, [statusData, modelName, dsModelName, dsJudgeModelName]);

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
        expected_answer: expectedAnswer,
        json_schema_text: jsonSchemaText,
        expected_tool: expectedTool,
        expected_phrases: phrasesRaw
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        selected_scorers: selectedScorers,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
        run_judge: runJudge,
        judge_model_name:
          providerMode === "mock" ? undefined : dsJudgeModelName || statusData?.judge_model || undefined,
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
        run_judge: dsRunJudge,
        judge_model_name: dsProviderMode === "mock" ? undefined : dsJudgeModelName || undefined,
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
        provider_mode: calProviderMode,
        model_name:
          calProviderMode === "mock" ? undefined : dsJudgeModelName || statusData?.judge_model || undefined,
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
        retriever_type: ragRetrieverType,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
        judge_model_name:
          providerMode === "mock" ? undefined : dsJudgeModelName || statusData?.judge_model || undefined,
        run_judge: ragRunJudge,
      }),
    onSuccess: (resp) => setRagResult(resp),
  });

  const ragCompareMutation = useMutation({
    mutationFn: () =>
      apiClient.compareRagRetrievers({
        dataset_name: "sample_rag_eval.jsonl",
        top_k: 3,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
        judge_model_name:
          providerMode === "mock" ? undefined : dsJudgeModelName || statusData?.judge_model || undefined,
        run_judge: ragRunJudge,
      }),
    onSuccess: (resp) => setRagCompareResult(resp.comparison),
  });

  const metaMutation = useMutation({
    mutationFn: () =>
      apiClient.runMetamorphic({
        dataset_name: "sample_eval.jsonl",
        max_cases: 3,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
        use_judge: metaUseJudge,
        persist: true,
      }),
    onSuccess: (resp) => setMetaResult(resp.report),
  });

  const repeatedMutation = useMutation({
    mutationFn: () =>
      apiClient.runRepeatedEvaluation({
        dataset_name: selectedDataset,
        provider_mode: dsProviderMode,
        model_name: dsProviderMode === "mock" ? undefined : dsModelName || undefined,
        repeats: dsRepeats,
      }),
    onSuccess: (resp) => setRepSummary(resp.repeated_summary),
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
    setExpectedAnswer(p.expectedAnswer);
    setJsonSchemaText(p.jsonSchemaText);
    setSelectedScorers(p.scorers);
  };

  const liveModels = (modelsData?.models ?? []).filter((m) => !m.is_mock);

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
      />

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

      {/* QUICK SINGLE PROMPT */}
      {activeTab === "quick" && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-5 min-w-0">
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
                <div className="space-y-1.5">
                  <label className="block text-xs font-medium text-zinc-700">
                    Model Selection
                  </label>
                  {liveModels.length > 0 && (
                    <Select
                      value={liveModels.some((m) => m.id === modelName) ? modelName : ""}
                      onChange={(e) => {
                        if (e.target.value) setModelName(e.target.value);
                      }}
                      className="text-xs"
                    >
                      <option value="">Choose from catalog or enter slug below...</option>
                      {liveModels.slice(0, 120).map((m) => (
                        <option key={`${m.provider}-${m.id}`} value={m.id}>
                          {m.name ?? m.id} [{m.id}]{m.is_free ? " · Free" : ""}
                        </option>
                      ))}
                    </Select>
                  )}
                  <Input
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    placeholder={
                      statusData?.generation_model ||
                      liveModels[0]?.id ||
                      "Leave blank for connected session / .env default"
                    }
                    className="font-mono text-xs"
                  />
                </div>
              )}

              {answerMode === "provided" && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                    Model Answer to Check
                  </label>
                  <Textarea
                    rows={3}
                    value={providedAnswer}
                    onChange={(e) => setProvidedAnswer(e.target.value)}
                  />
                </div>
              )}

              {selectedScorers.includes("required_facts") && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                    Required Key Facts (comma-separated)
                  </label>
                  <Input
                    value={phrasesRaw}
                    onChange={(e) => setPhrasesRaw(e.target.value)}
                    placeholder="e.g. 201, Created, new resource"
                  />
                </div>
              )}

              {selectedScorers.includes("exact_match") && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                    Expected Exact Answer
                  </label>
                  <Input
                    value={expectedAnswer}
                    onChange={(e) => setExpectedAnswer(e.target.value)}
                    placeholder="Expected exact normalized text..."
                  />
                </div>
              )}

              {selectedScorers.includes("json_schema") && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                    Expected JSON Schema
                  </label>
                  <Textarea
                    rows={4}
                    value={jsonSchemaText}
                    onChange={(e) => setJsonSchemaText(e.target.value)}
                    className="font-mono text-xs"
                    placeholder='{"type": "object", "required": ["status"]}'
                  />
                </div>
              )}

              {selectedScorers.includes("tool_usage") && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                    Expected Tool Name (optional)
                  </label>
                  <Input
                    value={expectedTool}
                    onChange={(e) => setExpectedTool(e.target.value)}
                    placeholder="calculator or knowledge_search"
                  />
                </div>
              )}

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
                                ? "border-zinc-900 bg-zinc-900 text-white"
                                : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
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

              <label className="flex items-center gap-2 text-xs font-medium text-zinc-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={runJudge}
                  onChange={(e) => setRunJudge(e.target.checked)}
                  className="rounded border-zinc-300 text-zinc-900 accent-zinc-900"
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
                            <CheckCircle2 className="h-4 w-4 text-emerald-600 mt-0.5 shrink-0" />
                          ) : (
                            <XCircle className="h-4 w-4 text-rose-600 mt-0.5 shrink-0" />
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
                    <div className="rounded-xl border border-teal-200/80 bg-teal-50/40 p-4 space-y-2">
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <span className="text-xs font-semibold uppercase tracking-wide text-teal-900 flex items-center gap-1.5">
                          <Scale className="h-3.5 w-3.5" /> AI Quality Judge (1–5)
                        </span>
                        <span className="text-xs font-mono text-teal-700">
                          {String(singleResult.judge_outcome.judge_model ?? "")}
                        </span>
                      </div>
                      {"relevance_score" in singleResult.judge_outcome ? (
                        <>
                          <div className="grid grid-cols-3 gap-2 text-center">
                            <div className="rounded-lg bg-white p-2 border border-teal-100">
                              <div className="text-[11px] text-zinc-500">Relevance</div>
                              <div className="text-base font-semibold text-zinc-900">
                                {String(singleResult.judge_outcome.relevance_score)} / 5
                              </div>
                            </div>
                            <div className="rounded-lg bg-white p-2 border border-teal-100">
                              <div className="text-[11px] text-zinc-500">Groundedness</div>
                              <div className="text-base font-semibold text-zinc-900">
                                {singleResult.judge_outcome.groundedness_score !== null &&
                                singleResult.judge_outcome.groundedness_score !== undefined
                                  ? `${String(singleResult.judge_outcome.groundedness_score)} / 5`
                                  : "N/A"}
                              </div>
                            </div>
                            <div className="rounded-lg bg-white p-2 border border-teal-100">
                              <div className="text-[11px] text-zinc-500">Completeness</div>
                              <div className="text-base font-semibold text-zinc-900">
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
              {ragCompareResult && (
                <div className="rounded-lg border border-zinc-200 bg-zinc-50/70 p-3.5 text-xs space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-zinc-900">
                      Side-by-Side Retriever Benchmark
                    </span>
                    <span className="font-mono text-[11px] text-zinc-500">
                      top_k={String(ragCompareResult.top_k ?? 3)}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {(["tfidf_summary", "embedding_summary"] as const).map((key) => {
                      const s = (ragCompareResult[key] as Record<string, unknown>) ?? {};
                      return (
                        <div
                          key={key}
                          className="rounded-md border border-zinc-200 bg-white p-2.5 space-y-1"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold uppercase text-zinc-900">
                              {String(s.retriever_type ?? key)}
                            </span>
                            <span className="font-mono text-[10px] text-zinc-500">
                              {String(s.retriever_backend ?? "")}
                            </span>
                          </div>
                          <div className="grid grid-cols-2 gap-1 font-mono text-[11px] text-zinc-700">
                            <span>
                              Hit@k:{" "}
                              {s.mean_hit_rate_at_k != null
                                ? formatPercent(Number(s.mean_hit_rate_at_k))
                                : "N/A"}
                            </span>
                            <span>
                              Precision:{" "}
                              {s.mean_context_precision != null
                                ? formatPercent(Number(s.mean_context_precision))
                                : "N/A"}
                            </span>
                            <span>
                              Recall:{" "}
                              {s.mean_context_recall != null
                                ? formatPercent(Number(s.mean_context_recall))
                                : "N/A"}
                            </span>
                            <span>
                              Faithfulness:{" "}
                              {s.mean_faithfulness != null
                                ? formatPercent(Number(s.mean_faithfulness))
                                : "N/A"}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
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
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                    Repeats (Variance Check)
                  </label>
                  <Select
                    value={String(dsRepeats)}
                    onChange={(e) => setDsRepeats(Number(e.target.value) || 1)}
                  >
                    <option value="1">1 Run (Standard)</option>
                    <option value="3">3 Repeats (Variance + CI)</option>
                    <option value="5">5 Repeats (Variance + CI)</option>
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
                  <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={dsRunJudge}
                      onChange={(e) => setDsRunJudge(e.target.checked)}
                      className="rounded border-zinc-300 text-zinc-900 accent-zinc-900"
                    />
                    Run independent LLM-as-a-Judge across cases
                  </label>
                  {dsRunJudge && dsProviderMode !== "mock" && (
                    <Input
                      value={dsJudgeModelName}
                      onChange={(e) => setDsJudgeModelName(e.target.value)}
                      placeholder={statusData?.judge_model || "Independent judge model slug"}
                      className="w-full sm:w-64 h-8 text-xs font-mono"
                    />
                  )}
                  {isAdvanced && (
                    <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={enableLogprobs}
                        onChange={(e) => setEnableLogprobs(e.target.checked)}
                        className="rounded border-zinc-300 text-zinc-900 accent-zinc-900"
                      />
                      Capture token logprobs (supporting real APIs)
                    </label>
                  )}
                  <div>
                  <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                    Repeats (Variance Check)
                  </label>
                  <Select
                    value={String(dsRepeats)}
                    onChange={(e) => setDsRepeats(Number(e.target.value) || 1)}
                  >
                    <option value="1">1 Run (Standard)</option>
                    <option value="3">3 Repeats (Variance + CI)</option>
                    <option value="5">5 Repeats (Variance + CI)</option>
                  </Select>
                </div>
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

                <div className="flex flex-wrap gap-2">
                  {dsRepeats >= 2 && (
                    <Button
                      variant="outline"
                      disabled={
                        repeatedMutation.isPending || (dsProviderMode !== "mock" && !confirmLiveDs)
                      }
                      onClick={() => repeatedMutation.mutate()}
                    >
                      {repeatedMutation.isPending ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" /> Running {dsRepeats}x Variance...
                        </>
                      ) : (
                        <>Measure Variance ({dsRepeats}x)</>
                      )}
                    </Button>
                  )}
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
              </div>

              {repeatedMutation.isError && (
                <Alert variant="error" title="Variance evaluation failed">
                  {(repeatedMutation.error as Error).message}
                </Alert>
              )}
              {datasetMutation.isError && (
                <Alert variant="error" title="Dataset run submission failed">
                  {(datasetMutation.error as Error).message}
                </Alert>
              )}
              {activeJob?.status === "failed" && (
                <Alert variant="error" title="Background run failed">
                  {activeJob.error}
                </Alert>
              )}
            </CardContent>
          </Card>

          {repSummary && (
            <Card>
              <CardHeader>
                <CardTitle>Repeated-Runs Variance Summary ({String(repSummary.repeats)}x)</CardTitle>
                <CardDescription>
                  Measures model pass-rate stability and per-case flakiness across repeated runs.
                </CardDescription>
              </CardHeader>
              <CardContent className="grid grid-cols-1 gap-3 sm:grid-cols-4">
                <StatCard
                  label="Mean Pass Rate"
                  value={formatPercent(repSummary.pass_rate_mean as number | null)}
                  hint={`Std dev: ${
                    repSummary.pass_rate_std !== null && repSummary.pass_rate_std !== undefined
                      ? `${(Number(repSummary.pass_rate_std) * 100).toFixed(2)}%`
                      : "N/A"
                  }`}
                  tone="brand"
                />
                <StatCard
                  label="Range (Min – Max)"
                  value={`${formatPercent(repSummary.pass_rate_min as number | null)} – ${formatPercent(
                    repSummary.pass_rate_max as number | null
                  )}`}
                />
                <StatCard
                  label="95% Bootstrap CI"
                  value={(() => {
                    const ci = repSummary.pass_rate_ci as Record<string, number> | null | undefined;
                    return ci ? `[${(ci.lower * 100).toFixed(1)}%, ${(ci.upper * 100).toFixed(1)}%]` : "N/A";
                  })()}
                />
                <StatCard
                  label="Flaky Cases"
                  value={String((repSummary.flaky_case_ids as unknown[] | undefined)?.length ?? 0)}
                  hint={
                    (repSummary.flaky_case_ids as string[] | undefined)?.join(", ") ||
                    "0 flipped cases"
                  }
                />
              </CardContent>
            </Card>
          )}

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
            <div className="flex flex-wrap items-center gap-2">
              <Select
                value={calProviderMode}
                onChange={(e) => setCalProviderMode(e.target.value as ProviderMode)}
                className="w-40"
              >
                <option value="mock">Mock Judge</option>
                <option value="openrouter">OpenRouter</option>
                <option value="openai_compatible">OpenAI-Compat</option>
              </Select>
              <Select
                value={calDataset}
                onChange={(e) => setCalDataset(e.target.value)}
                className="w-52"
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
            {calMutation.isError && (
              <Alert variant="error" title="Calibration run failed">
                {(calMutation.error as Error).message}
              </Alert>
            )}
            {!calResult ? (
              <p className="text-sm text-zinc-500 py-8 text-center">
                Click <strong>Run Calibration</strong> to compare judge agreement against{" "}
                <code>judge_calibration.jsonl</code>.
              </p>
            ) : (
              <>
                <Alert variant="info" title="Calibration Scope Note">
                  {String(calResult.limitations_notice ?? "")}
                </Alert>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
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
                  <StatCard
                    label="Exact Agreement"
                    value={formatPercent(calResult.overall_exact_agreement_rate as number | null)}
                    hint={`${String(calResult.exact_agreement_count ?? 0)} exact dim matches`}
                    tone="brand"
                  />
                </div>
                {Array.isArray(calResult.items) && (
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={calResult.items as Array<Record<string, unknown>>}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#E4E4E7" />
                        <XAxis dataKey="id" tick={{ fontSize: 11, fill: "#71717A" }} />
                        <YAxis domain={[0, 4]} tick={{ fontSize: 11, fill: "#71717A" }} />
                        <Tooltip />
                        <Bar
                          dataKey="max_abs_error"
                          name="Max |Judge - Human|"
                          fill="#0D9488"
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
          <Card className="min-w-0">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <BookOpen className="h-4 w-4 text-teal-600" />
                Local Knowledge Base QA (RAG)
              </CardTitle>
              <CardDescription>
                Compare TF-IDF lexical retrieval vs. dense Embedding retrieval over local Markdown
                docs plus context-grounded answering.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap gap-2">
                <Input
                  value={ragQuestion}
                  onChange={(e) => setRagQuestion(e.target.value)}
                  placeholder="Ask a question about HTTP, Auth, Indexing, or AI Safety..."
                  className="flex-1 min-w-[200px]"
                />
                <Select
                  value={ragRetrieverType}
                  onChange={(e) =>
                    setRagRetrieverType(e.target.value as "tfidf" | "embedding")
                  }
                  className="w-40"
                >
                  <option value="tfidf">TF-IDF Lexical</option>
                  <option value="embedding">Dense Embedding</option>
                </Select>
                <Button
                  variant="primary"
                  disabled={ragMutation.isPending}
                  onClick={() => ragMutation.mutate()}
                >
                  {ragMutation.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : "Ask KB"}
                </Button>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="flex items-center gap-2 text-xs text-zinc-600 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={ragRunJudge}
                    onChange={(e) => setRagRunJudge(e.target.checked)}
                    className="rounded border-zinc-300 text-zinc-900 accent-zinc-900"
                  />
                  Score Groundedness with independent Judge Model
                </label>
                <Button
                  variant="outline"
                  disabled={ragCompareMutation.isPending}
                  onClick={() => ragCompareMutation.mutate()}
                >
                  {ragCompareMutation.isPending ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Scale className="h-3.5 w-3.5" />
                  )}
                  Compare TF-IDF vs Embedding (7 Cases)
                </Button>
              </div>
              {ragMutation.isError && (
                <Alert variant="error" title="RAG evaluation failed">
                  {(ragMutation.error as Error).message}
                </Alert>
              )}
              {ragResult && (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge variant={ragResult.has_sufficient_context ? "success" : "warning"}>
                      {ragResult.has_sufficient_context
                        ? "Context Retrieved"
                        : "Retrieval Miss / Insufficient Context"}
                    </Badge>
                    <Badge variant="neutral">
                      {String(ragResult.retriever_backend ?? ragResult.retriever_type ?? "tfidf")}
                    </Badge>
                    {ragResult.faithfulness !== null && ragResult.faithfulness !== undefined && (
                      <Badge variant="neutral">
                        Faithfulness: {(Number(ragResult.faithfulness) * 100).toFixed(1)}%
                      </Badge>
                    )}
                    {Boolean(ragResult.failure_attribution) &&
                      ragResult.failure_attribution !== "none" && (
                        <Badge variant="danger">
                          Attribution: {String(ragResult.failure_attribution)}
                        </Badge>
                      )}
                  </div>
                  <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3 text-sm text-zinc-800">
                    {String(ragResult.answer ?? "")}
                  </div>
                  <div className="text-xs font-medium text-zinc-500">
                    Sources:{" "}
                    {(ragResult.source_filenames as string[] | undefined)?.join(", ") ||
                      "Insufficient context found"}
                  </div>
                  {Boolean(ragResult.judge_outcome) && (
                    <div className="rounded-lg border border-teal-200 bg-teal-50/40 p-3 text-xs space-y-1.5">
                      <div className="flex items-center justify-between font-semibold text-teal-900">
                        <span>Judge Groundedness Check</span>
                        <span className="font-mono">
                          {String((ragResult.judge_outcome as Record<string, unknown>).judge_model ?? "")}
                        </span>
                      </div>
                      {"relevance_score" in (ragResult.judge_outcome as Record<string, unknown>) ? (
                        <>
                          <div className="flex flex-wrap gap-3 font-mono text-zinc-800">
                            <span>
                              Rel: {String((ragResult.judge_outcome as Record<string, unknown>).relevance_score)}/5
                            </span>
                            <span>
                              Ground:{" "}
                              {String((ragResult.judge_outcome as Record<string, unknown>).groundedness_score ?? "N/A")}
                            </span>
                            <span>
                              Comp: {String((ragResult.judge_outcome as Record<string, unknown>).completeness_score)}/5
                            </span>
                          </div>
                          <p className="text-zinc-700">
                            {String((ragResult.judge_outcome as Record<string, unknown>).overall_summary ?? "")}
                          </p>
                        </>
                      ) : (
                        <p className="text-rose-700">
                          Judge error: {String((ragResult.judge_outcome as Record<string, unknown>).error_message ?? "Failed")}
                        </p>
                      )}
                    </div>
                  )}
                  {Array.isArray(ragResult.retrieved_chunks) &&
                    ragResult.retrieved_chunks.length > 0 && (
                      <div className="space-y-1.5">
                        {(ragResult.retrieved_chunks as Array<Record<string, unknown>>).map(
                          (item, idx) => {
                            const chunk = (item.chunk as Record<string, unknown>) ?? {};
                            return (
                              <div
                                key={idx}
                                className="rounded-md border border-slate-200 bg-white p-2.5 text-xs text-slate-600"
                              >
                                <div className="flex justify-between font-mono text-[11px] text-slate-500 mb-1">
                                  <span>{String(chunk.filename ?? "doc")}</span>
                                  <span>Score: {Number(item.score ?? 0).toFixed(3)}</span>
                                </div>
                                <p className="line-clamp-3">{String(chunk.text ?? "")}</p>
                              </div>
                            );
                          }
                        )}
                      </div>
                    )}
                </div>
              )}
              {ragCompareResult && (
                <div className="rounded-lg border border-zinc-200 bg-zinc-50/70 p-3.5 text-xs space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-zinc-900">
                      Side-by-Side Retriever Benchmark
                    </span>
                    <span className="font-mono text-[11px] text-zinc-500">
                      top_k={String(ragCompareResult.top_k ?? 3)}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {(["tfidf_summary", "embedding_summary"] as const).map((key) => {
                      const s = (ragCompareResult[key] as Record<string, unknown>) ?? {};
                      return (
                        <div
                          key={key}
                          className="rounded-md border border-zinc-200 bg-white p-2.5 space-y-1"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold uppercase text-zinc-900">
                              {String(s.retriever_type ?? key)}
                            </span>
                            <span className="font-mono text-[10px] text-zinc-500">
                              {String(s.retriever_backend ?? "")}
                            </span>
                          </div>
                          <div className="grid grid-cols-2 gap-1 font-mono text-[11px] text-zinc-700">
                            <span>
                              Hit@k:{" "}
                              {s.mean_hit_rate_at_k != null
                                ? formatPercent(Number(s.mean_hit_rate_at_k))
                                : "N/A"}
                            </span>
                            <span>
                              Precision:{" "}
                              {s.mean_context_precision != null
                                ? formatPercent(Number(s.mean_context_precision))
                                : "N/A"}
                            </span>
                            <span>
                              Recall:{" "}
                              {s.mean_context_recall != null
                                ? formatPercent(Number(s.mean_context_recall))
                                : "N/A"}
                            </span>
                            <span>
                              Faithfulness:{" "}
                              {s.mean_faithfulness != null
                                ? formatPercent(Number(s.mean_faithfulness))
                                : "N/A"}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          <Card className="min-w-0">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-teal-600" />
                Metamorphic Robustness Suite
              </CardTitle>
              <CardDescription>
                Tests whether paraphrasing, minor typos, or formatting changes break model consistency.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <label className="flex items-center gap-2 text-xs text-zinc-600 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={metaUseJudge}
                    onChange={(e) => setMetaUseJudge(e.target.checked)}
                    className="rounded border-zinc-300 text-zinc-900 accent-zinc-900"
                  />
                  Include Judge semantic entailment check
                </label>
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
              </div>
              {metaMutation.isError && (
                <Alert variant="error" title="Metamorphic suite failed">
                  {(metaMutation.error as Error).message}
                </Alert>
              )}
              {metaResult && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <StatCard
                      label="Consistency Rate"
                      value={formatPercent(metaResult.consistency_rate as number | null)}
                      tone="brand"
                    />
                    <StatCard
                      label="Consistent Variations"
                      value={`${String(metaResult.consistent_variations ?? 0)} / ${String(metaResult.valid_variations ?? 0)}`}
                    />
                  </div>
                  {Array.isArray(metaResult.case_results) && (
                    <div className="max-h-72 overflow-auto space-y-2">
                      {(metaResult.case_results as Array<Record<string, unknown>>).slice(0, 8).map((c, idx) => (
                        <div key={idx} className="rounded-md border border-zinc-200 bg-zinc-50/70 p-2.5 text-xs space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-mono font-semibold text-zinc-800">
                              {String(c.original_test_id ?? "")} · {String(c.transformation_name ?? "")}
                            </span>
                            <Badge variant={c.consistent ? "success" : "danger"}>
                              {c.consistent ? "Consistent" : "Drifted"}
                            </Badge>
                          </div>
                          <p className="text-zinc-600 line-clamp-2">{String(c.transformed_input ?? "")}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
              {ragCompareResult && (
                <div className="rounded-lg border border-zinc-200 bg-zinc-50/70 p-3.5 text-xs space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-zinc-900">
                      Side-by-Side Retriever Benchmark
                    </span>
                    <span className="font-mono text-[11px] text-zinc-500">
                      top_k={String(ragCompareResult.top_k ?? 3)}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {(["tfidf_summary", "embedding_summary"] as const).map((key) => {
                      const s = (ragCompareResult[key] as Record<string, unknown>) ?? {};
                      return (
                        <div
                          key={key}
                          className="rounded-md border border-zinc-200 bg-white p-2.5 space-y-1"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold uppercase text-zinc-900">
                              {String(s.retriever_type ?? key)}
                            </span>
                            <span className="font-mono text-[10px] text-zinc-500">
                              {String(s.retriever_backend ?? "")}
                            </span>
                          </div>
                          <div className="grid grid-cols-2 gap-1 font-mono text-[11px] text-zinc-700">
                            <span>
                              Hit@k:{" "}
                              {s.mean_hit_rate_at_k != null
                                ? formatPercent(Number(s.mean_hit_rate_at_k))
                                : "N/A"}
                            </span>
                            <span>
                              Precision:{" "}
                              {s.mean_context_precision != null
                                ? formatPercent(Number(s.mean_context_precision))
                                : "N/A"}
                            </span>
                            <span>
                              Recall:{" "}
                              {s.mean_context_recall != null
                                ? formatPercent(Number(s.mean_context_recall))
                                : "N/A"}
                            </span>
                            <span>
                              Faithfulness:{" "}
                              {s.mean_faithfulness != null
                                ? formatPercent(Number(s.mean_faithfulness))
                                : "N/A"}
                            </span>
                          </div>
                        </div>
                      );
                    })}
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
