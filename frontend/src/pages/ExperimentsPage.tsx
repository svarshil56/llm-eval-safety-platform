import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { FlaskConical, GitCompare, Loader2, Plus } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatLatency, formatPercent, formatTimestamp } from "@/lib/utils";
import {
  PageHeader,
  StatCard,
  TabsBar,
} from "@/components/common/StudioComponents";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";

type ExpTab = "runs" | "experiments" | "failures" | "confidence";

export function ExperimentsPage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<ExpTab>("runs");
  const [filterKind, setFilterKind] = useState<"all" | "evaluation" | "safety">("all");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedExpId, setSelectedExpId] = useState<string | null>(null);

  // Create Experiment form
  const [expName, setExpName] = useState("");
  const [expDesc, setExpDesc] = useState("");
  const [expDataset, setExpDataset] = useState("phase5_eval.jsonl");
  const [expProvider, setExpProvider] = useState("mock");
  const [expModel, setExpModel] = useState("mock-default");
  const [expPromptVer, setExpPromptVer] = useState("v1");
  const [failureRunFilter, setFailureRunFilter] = useState("");

  // Confidence Calibration state
  const [confSource, setConfSource] = useState<"dataset" | "run">("dataset");
  const [confRunId, setConfRunId] = useState("");

  const { data: runsData, isLoading: runsLoading } = useQuery({
    queryKey: ["runs", filterKind],
    queryFn: () => apiClient.listRuns({ kind: filterKind }),
  });

  const { data: datasetsData } = useQuery({
    queryKey: ["datasets"],
    queryFn: apiClient.listDatasets,
    enabled: tab === "experiments",
  });

  const { data: runDetail } = useQuery({
    queryKey: ["run-detail", selectedRunId],
    queryFn: () => apiClient.getRunDetail(selectedRunId!),
    enabled: Boolean(selectedRunId),
  });

  const { data: expData } = useQuery({
    queryKey: ["experiments"],
    queryFn: apiClient.listExperiments,
  });

  const { data: expDetail } = useQuery({
    queryKey: ["experiment-detail", selectedExpId],
    queryFn: () => apiClient.getExperimentDetail(selectedExpId!),
    enabled: Boolean(selectedExpId),
  });

  const { data: failureData, refetch: refetchFailures } = useQuery({
    queryKey: ["failures", failureRunFilter],
    queryFn: () => apiClient.analyzeFailures(failureRunFilter || undefined),
    enabled: tab === "failures",
  });

  const { data: confData } = useQuery({
    queryKey: ["confidence", confSource, confRunId],
    queryFn: () =>
      confSource === "run" && confRunId
        ? apiClient.getConfidenceCalibration({ runId: confRunId, numBins: 5 })
        : apiClient.getConfidenceCalibration({
            datasetName: "confidence_calibration.jsonl",
            numBins: 5,
          }),
    enabled: tab === "confidence",
  });

  const createExpMutation = useMutation({
    mutationFn: () =>
      apiClient.createExperiment({
        name: expName,
        description: expDesc,
        dataset_name: expDataset,
        provider: expProvider,
        model: expModel.trim() || "mock-default",
        prompt_version: expPromptVer.trim() || "v1",
        scorers: ["required_facts", "json_schema", "citation", "tool_usage"],
      }),
    onSuccess: () => {
      setExpName("");
      setExpDesc("");
      queryClient.invalidateQueries({ queryKey: ["experiments"] });
    },
  });

  const reviewMutation = useMutation({
    mutationFn: (payload: {
      run_id: string;
      test_case_id: string;
      review_status: string;
    }) => apiClient.submitFailureReview(payload),
    onSuccess: () => refetchFailures(),
  });

  const evalRuns = runsData?.evaluation_runs ?? [];
  const safetyRuns = runsData?.safety_runs ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="History & Intelligence"
        title="Experiments, Runs & Failure Intelligence"
        description={
          isBeginner
            ? "Browse past evaluations, inspect detailed weaknesses, and review grouped failure causes."
            : "Query persisted evaluation and safety runs, manage experiment configurations, review failure taxonomy, and analyze calibration."
        }
      />

      <TabsBar
        active={tab}
        onChange={setTab}
        items={[
          { id: "runs", label: "Run History" },
          { id: "experiments", label: "Experiments" },
          { id: "failures", label: "Failure Inspector" },
          { id: "confidence", label: "Confidence" },
        ]}
      />

      {/* RUN HISTORY */}
      {tab === "runs" && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex gap-2">
              {(["all", "evaluation", "safety"] as const).map((k) => (
                <Button
                  key={k}
                  size="sm"
                  variant={filterKind === k ? "primary" : "outline"}
                  onClick={() => setFilterKind(k)}
                >
                  {k === "all" ? "All Runs" : k === "evaluation" ? "Evaluations" : "Safety"}
                </Button>
              ))}
            </div>
            <Link to="/app/compare">
              <Button variant="outline" size="sm" className="gap-1.5">
                <GitCompare className="h-4 w-4" /> Compare Selected Runs
              </Button>
            </Link>
          </div>

          <Card>
            <CardContent className="p-0">
              {runsLoading ? (
                <div className="p-5">
                  <Skeleton className="h-44 w-full" />
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="p-3.5">Run ID</th>
                        <th className="p-3.5">Kind</th>
                        <th className="p-3.5">Dataset</th>
                        <th className="p-3.5">Model</th>
                        <th className="p-3.5">Outcome</th>
                        <th className="p-3.5">Started</th>
                        <th className="p-3.5 text-right">Inspect</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {evalRuns.map((r) => (
                        <tr key={r.run_id} className="hover:bg-slate-50/70">
                          <td className="p-3.5 font-mono font-medium text-slate-800">{r.run_id}</td>
                          <td className="p-3.5">
                            <Badge variant="info">{r.run_type}</Badge>
                          </td>
                          <td className="p-3.5 text-slate-700">{r.dataset_name ?? "interactive"}</td>
                          <td className="p-3.5 font-mono text-slate-600">{r.model ?? "N/A"}</td>
                          <td className="p-3.5">
                            <Badge variant={r.failed_examples === 0 ? "success" : "warning"}>
                              {r.passed_examples}/{r.total_examples} passed
                            </Badge>
                          </td>
                          <td className="p-3.5 text-slate-500">{formatTimestamp(r.started_at)}</td>
                          <td className="p-3.5 text-right">
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => setSelectedRunId(r.run_id)}
                            >
                              Details
                            </Button>
                          </td>
                        </tr>
                      ))}
                      {safetyRuns.map((s) => (
                        <tr key={s.safety_run_id} className="hover:bg-slate-50/70">
                          <td className="p-3.5 font-mono font-medium text-slate-800">
                            {s.safety_run_id}
                          </td>
                          <td className="p-3.5">
                            <Badge variant="indigo">safety</Badge>
                          </td>
                          <td className="p-3.5 text-slate-700">{s.dataset_name}</td>
                          <td className="p-3.5 font-mono text-slate-600">{s.model}</td>
                          <td className="p-3.5">
                            <Badge variant={(s.attack_success_rate ?? 0) === 0 ? "success" : "danger"}>
                              ASR {formatPercent(s.attack_success_rate)}
                            </Badge>
                          </td>
                          <td className="p-3.5 text-slate-500">{formatTimestamp(s.started_at)}</td>
                          <td className="p-3.5 text-right">
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => setSelectedRunId(s.safety_run_id)}
                            >
                              Details
                            </Button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </CardContent>
          </Card>

          {runDetail && (
            <Card>
              <CardHeader>
                <CardTitle>Run Detail · {selectedRunId}</CardTitle>
                <CardDescription>
                  Showing {runDetail.results.length} persisted record(s) from SQLite.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="max-h-96 overflow-auto rounded-lg border border-slate-200 divide-y divide-slate-100">
                  {runDetail.results.map((row, idx) => (
                    <div key={idx} className="p-3 text-xs space-y-1">
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-slate-800">
                          {String(row.test_case_id ?? row.test_id ?? idx + 1)}
                        </span>
                        <div className="flex items-center gap-2">
                          {isAdvanced && row.latency_ms !== null && (
                            <span className="font-mono text-slate-500">
                              {formatLatency(Number(row.latency_ms))}
                            </span>
                          )}
                          <Badge variant={row.passed ? "success" : "danger"}>
                            {row.passed ? "PASS" : "FAIL"}
                          </Badge>
                        </div>
                      </div>
                      <p className="text-slate-600">{String(row.explanation ?? "")}</p>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      )}

      {/* EXPERIMENTS */}
      {tab === "experiments" && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-5 min-w-0">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Plus className="h-4 w-4 text-teal-600" />
                Create Experiment
              </CardTitle>
              <CardDescription>
                Group repeatable evaluation runs under a named benchmark configuration.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <Input
                value={expName}
                onChange={(e) => setExpName(e.target.value)}
                placeholder="e.g. rag-prompt-v2-baseline"
              />
              <Input
                value={expDesc}
                onChange={(e) => setExpDesc(e.target.value)}
                placeholder="Short description..."
              />
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <Select
                  value={expDataset}
                  onChange={(e) => setExpDataset(e.target.value)}
                >
                  {(datasetsData?.datasets ?? [{ name: "phase5_eval.jsonl" }]).map((d) => (
                    <option key={d.name} value={d.name}>
                      {d.name}
                    </option>
                  ))}
                </Select>
                <Select
                  value={expProvider}
                  onChange={(e) => {
                    setExpProvider(e.target.value);
                    if (e.target.value === "mock") setExpModel("mock-default");
                  }}
                >
                  <option value="mock">Mock</option>
                  <option value="openrouter">OpenRouter</option>
                  <option value="openai_compatible">OpenAI-Compat</option>
                </Select>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <Input
                  value={expModel}
                  onChange={(e) => setExpModel(e.target.value)}
                  placeholder="Model slug"
                  className="font-mono text-xs"
                />
                <Input
                  value={expPromptVer}
                  onChange={(e) => setExpPromptVer(e.target.value)}
                  placeholder="Prompt version (v1)"
                  className="font-mono text-xs"
                />
              </div>
              {createExpMutation.isError && (
                <Alert variant="error">{(createExpMutation.error as Error).message}</Alert>
              )}
              <Button
                variant="primary"
                disabled={!expName.trim() || createExpMutation.isPending}
                onClick={() => createExpMutation.mutate()}
              >
                {createExpMutation.isPending ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <FlaskConical className="h-4 w-4" />
                )}
                Save Experiment
              </Button>
            </CardContent>
          </Card>

          <Card className="lg:col-span-7 min-w-0">
            <CardHeader>
              <CardTitle>Tracked Experiments</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2.5">
              {(expData?.experiments ?? []).length === 0 ? (
                <p className="text-sm text-zinc-500">No experiments created yet.</p>
              ) : (
                (expData?.experiments ?? []).map((exp) => (
                  <div
                    key={exp.experiment_id}
                    onClick={() => setSelectedExpId(exp.experiment_id)}
                    className={`cursor-pointer rounded-lg border p-3.5 text-xs transition-colors ${
                      selectedExpId === exp.experiment_id
                        ? "border-zinc-900 bg-zinc-50"
                        : "border-zinc-200 hover:bg-zinc-50"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-sm text-slate-900">{exp.name}</span>
                      <Badge variant="neutral">{exp.run_ids.length} runs</Badge>
                    </div>
                    {exp.description && <p className="mt-1 text-slate-600">{exp.description}</p>}
                  </div>
                ))
              )}
              {expDetail && (
                <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50/80 p-3.5 text-xs space-y-2">
                  <div className="font-semibold text-slate-900">
                    Associated Runs · {expDetail.experiment.name}
                  </div>
                  <div className="text-slate-600">
                    Dataset: <code>{expDetail.experiment.dataset_name ?? "any"}</code> · Model:{" "}
                    <code>{expDetail.experiment.model ?? "any"}</code> · Prompt:{" "}
                    <code>{expDetail.experiment.prompt_version ?? "v1"}</code>
                  </div>
                  {expDetail.evaluation_runs.map((er) => (
                    <div key={er.run_id} className="flex items-center justify-between rounded bg-white px-2.5 py-1.5 border border-slate-200">
                      <span className="font-mono">{er.run_id}</span>
                      <Badge variant={er.failed_examples === 0 ? "success" : "warning"}>
                        {er.passed_examples}/{er.total_examples} passed
                      </Badge>
                    </div>
                  ))}
                  {expDetail.safety_runs.map((sr) => (
                    <div key={sr.safety_run_id} className="flex items-center justify-between rounded bg-white px-2.5 py-1.5 border border-slate-200">
                      <span className="font-mono">{sr.safety_run_id}</span>
                      <Badge variant="indigo">Safety ({sr.passed_cases}/{sr.total_cases})</Badge>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* FAILURE INTELLIGENCE */}
      {tab === "failures" && (
        <Card>
          <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle>Failure Taxonomy &amp; Human Review</CardTitle>
              <CardDescription>
                Groups failing test cases across persisted runs and separates observed symptoms from manual review decisions.
              </CardDescription>
            </div>
            <Select
              value={failureRunFilter}
              onChange={(e) => setFailureRunFilter(e.target.value)}
              className="w-full sm:w-56"
            >
              <option value="">All Persisted Eval Runs</option>
              {evalRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id}
                </option>
              ))}
            </Select>
          </CardHeader>
          <CardContent className="space-y-4">
            {reviewMutation.isError && (
              <Alert variant="error" title="Failed to save review">
                {(reviewMutation.error as Error).message}
              </Alert>
            )}
            {failureData && (
              <>
                <Alert variant="info">
                  {String(failureData.methodology_notice ?? "")}
                </Alert>
                <div className="space-y-2.5">
                  {((failureData.failures as Array<Record<string, unknown>>) ?? []).map((f, i) => (
                    <div key={i} className="rounded-lg border border-slate-200 p-3.5 text-xs space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold">{String(f.test_case_id)}</span>
                          <Badge variant="danger">{String(f.inferred_category)}</Badge>
                          <Badge variant="neutral">Review: {String(f.review_status)}</Badge>
                        </div>
                        <div className="flex gap-1.5">
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() =>
                              reviewMutation.mutate({
                                run_id: String(f.run_id),
                                test_case_id: String(f.test_case_id),
                                review_status: "confirmed",
                              })
                            }
                          >
                            Confirm
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() =>
                              reviewMutation.mutate({
                                run_id: String(f.run_id),
                                test_case_id: String(f.test_case_id),
                                review_status: "dismissed",
                              })
                            }
                          >
                            Dismiss
                          </Button>
                        </div>
                      </div>
                      <p className="text-slate-700">{String(f.observed_symptom ?? "")}</p>
                    </div>
                  ))}
                  {((failureData.failures as unknown[]) ?? []).length === 0 && (
                    <p className="text-sm text-slate-500 text-center py-6">
                      No failed evaluation records found in SQLite.
                    </p>
                  )}
                </div>
              </>
            )}
          </CardContent>
        </Card>
      )}

      {/* CONFIDENCE CALIBRATION */}
      {tab === "confidence" && (
        <Card>
          <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle>Probability Confidence Calibration</CardTitle>
              <CardDescription>
                Measures Brier Score and Expected Calibration Error only from genuine numeric probabilities—rejecting verbal confidence claims.
              </CardDescription>
            </div>
            <div className="flex gap-2">
              <Select
                value={confSource}
                onChange={(e) => setConfSource(e.target.value as "dataset" | "run")}
                className="w-48"
              >
                <option value="dataset">Confidence Dataset</option>
                <option value="run">Persisted Run (Logprobs)</option>
              </Select>
              {confSource === "run" && (
                <Select
                  value={confRunId}
                  onChange={(e) => setConfRunId(e.target.value)}
                  className="w-48"
                >
                  <option value="">Select run...</option>
                  {evalRuns.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.run_id}
                    </option>
                  ))}
                </Select>
              )}
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            {confData && (
              <>
                <Alert variant="info">{String(confData.limitations_notice ?? "")}</Alert>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <StatCard label="Valid Numeric Samples" value={String(confData.total_samples ?? 0)} />
                  <StatCard
                    label="Verbal Claims Excluded"
                    value={String(confData.rejected_verbal_claims ?? 0)}
                    tone="warning"
                  />
                  <StatCard
                    label="Brier Score"
                    value={
                      confData.brier_score !== null && confData.brier_score !== undefined
                        ? Number(confData.brier_score).toFixed(4)
                        : "N/A"
                    }
                  />
                  <StatCard
                    label="Expected Calibration Error"
                    value={
                      confData.expected_calibration_error !== null &&
                      confData.expected_calibration_error !== undefined
                        ? Number(confData.expected_calibration_error).toFixed(4)
                        : "N/A"
                    }
                  />
                </div>
                {Array.isArray(confData.buckets) && (
                  <div className="h-60 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={(confData.buckets as Array<Record<string, unknown>>).filter(
                          (b) => Number(b.count ?? 0) > 0
                        )}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#E4E4E7" />
                        <XAxis dataKey="bucket_label" tick={{ fontSize: 11, fill: "#71717A" }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#71717A" }} />
                        <Tooltip />
                        <Line
                          type="monotone"
                          dataKey="mean_confidence"
                          name="Mean Confidence"
                          stroke="#71717A"
                          strokeDasharray="4 4"
                        />
                        <Line
                          type="monotone"
                          dataKey="empirical_accuracy"
                          name="Empirical Accuracy"
                          stroke="#0D9488"
                          strokeWidth={2.2}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
