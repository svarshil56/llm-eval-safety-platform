import React, { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { GitCompare, Loader2, Play, ShieldCheck, TriangleAlert } from "lucide-react";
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
import type { ProviderMode } from "@/types/api";
import { ModelSelector } from "@/components/common/ModelSelector";
import {
  EmptyState,
  PageHeader,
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
import { Select } from "@/components/ui/input";

export function ComparePage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<"models" | "runs">("models");

  // Multi-model benchmark state
  const [benchDataset, setBenchDataset] = useState("sample_eval.jsonl");
  const [modelAMode, setModelAMode] = useState<ProviderMode>("mock");
  const [modelAId, setModelAId] = useState("mock-default");
  const [modelBMode, setModelBMode] = useState<ProviderMode>("mock");
  const [modelBId, setModelBId] = useState("mock-default");
  const [includeJudge, setIncludeJudge] = useState(false);
  const [judgeModelId, setJudgeModelId] = useState("");
  const [confirmLiveCompare, setConfirmLiveCompare] = useState(false);
  const [benchResult, setBenchResult] = useState<{
    dataset_name: string;
    entries: Array<Record<string, unknown>>;
    tradeoff_notes: string[];
  } | null>(null);

  // Historical run comparison state
  const { data: runsData, isLoading } = useQuery({
    queryKey: ["runs"],
    queryFn: () => apiClient.listRuns({ kind: "all" }),
  });
  const { data: datasetsData } = useQuery({
    queryKey: ["datasets"],
    queryFn: apiClient.listDatasets,
  });
  const { data: catalog } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiClient.getModels(false),
  });
  const { data: statusData } = useQuery({
    queryKey: ["provider-status"],
    queryFn: apiClient.getProviderStatus,
  });

  const evalDatasets = (datasetsData?.datasets ?? []).filter((d) => d.kind === "eval" && d.valid);
  const options = runsData?.exportable_options ?? [];
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
  const [requireSig, setRequireSig] = useState(false);
  const [result, setResult] = useState<{
    comparison: Record<string, unknown>;
    regression: Record<string, unknown> | null;
  } | null>(null);

  useEffect(() => {
    if (options.length >= 2 && !baselineId && !candidateId) {
      setBaselineId(options[1].run_id);
      setCandidateId(options[0].run_id);
    } else if (options.length === 1 && !baselineId) {
      setBaselineId(options[0].run_id);
      setCandidateId(options[0].run_id);
    }
  }, [options, baselineId, candidateId]);

  useEffect(() => {
    if (statusData?.judge_model && !judgeModelId) {
      setJudgeModelId(statusData.judge_model);
    }
  }, [statusData, judgeModelId]);

  const multiMutation = useMutation({
    mutationFn: () =>
      apiClient.compareModels({
        dataset_name: benchDataset,
        targets: [
          {
            provider_mode: modelAMode,
            model_name: modelAId === "mock-default" ? undefined : modelAId,
            label: `Model A (${modelAId})`,
          },
          {
            provider_mode: modelBMode,
            model_name: modelBId === "mock-default" ? undefined : modelBId,
            label: `Model B (${modelBId})`,
          },
        ],
        run_judge: includeJudge,
        judge_model_name: judgeModelId || undefined,
        persist: true,
      }),
    onSuccess: (resp) => {
      setBenchResult(resp);
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
  });

  const compareMutation = useMutation({
    mutationFn: () =>
      apiClient.compareRuns({
        baseline_run_id: baselineId,
        candidate_run_id: candidateId,
        include_regression_gate: true,
        require_statistical_significance: requireSig,
      }),
    onSuccess: (resp) => setResult(resp),
  });

  const needsLiveConfirm = modelAMode !== "mock" || modelBMode !== "mock";
  const comp = result?.comparison;
  const reg = result?.regression;
  const benchmark = comp?.benchmark_comparison as Record<string, unknown> | undefined;
  const safetyCmp = comp?.safety_comparison as Record<string, unknown> | undefined;
  const baselineSum = benchmark?.baseline as Record<string, unknown> | undefined;
  const candidateSum = benchmark?.candidate as Record<string, unknown> | undefined;
  const deltaSum = benchmark?.delta as Record<string, unknown> | undefined;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Model Comparison"
        title="Compare Models & Benchmark Runs"
        description={
          isBeginner
            ? "Run the same test set on two models side-by-side or compare saved runs to see quality, speed, and cost trade-offs."
            : "Multi-model dataset benchmarking, paired historical comparisons, regression gates, and dataset compatibility checks."
        }
      />

      <TabsBar
        active={tab}
        onChange={setTab}
        items={[
          { id: "models", label: "Benchmark Multiple Models" },
          { id: "runs", label: "Compare Historical Runs" },
        ]}
      />

      {tab === "models" && (
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Run Same Dataset Across Multiple Models</CardTitle>
              <CardDescription>
                Evaluates each chosen model identically and persists both runs for traceability.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Evaluation Dataset
                  </label>
                  <Select
                    value={benchDataset}
                    onChange={(e) => setBenchDataset(e.target.value)}
                  >
                    {(evalDatasets.length > 0
                      ? evalDatasets
                      : [{ name: "sample_eval.jsonl", record_count: 10 }]
                    ).map((d) => (
                      <option key={d.name} value={d.name}>
                        {d.name} ({d.record_count ?? "?"} cases)
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="flex items-end pb-1">
                  <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={includeJudge}
                      onChange={(e) => setIncludeJudge(e.target.checked)}
                      className="rounded border-zinc-300 text-zinc-900 accent-zinc-900"
                    />
                    Include independent LLM-as-a-Judge scores (Relevance / Completeness)
                  </label>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <ModelSelector
                  label="Model A"
                  models={catalog?.models ?? []}
                  value={modelAId}
                  onChange={(id, prov) => {
                    setModelAId(id);
                    setModelAMode(prov === "mock" ? "mock" : "openrouter");
                  }}
                />
                <ModelSelector
                  label="Model B"
                  models={catalog?.models ?? []}
                  value={modelBId}
                  onChange={(id, prov) => {
                    setModelBId(id);
                    setModelBMode(prov === "mock" ? "mock" : "openrouter");
                  }}
                />
              </div>

              {needsLiveConfirm && (
                <label className="flex items-center gap-2 text-xs font-medium text-amber-800 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={confirmLiveCompare}
                    onChange={(e) => setConfirmLiveCompare(e.target.checked)}
                  />
                  Confirm live OpenRouter API benchmark calls across both models
                </label>
              )}

              {multiMutation.isError && (
                <Alert variant="error" title="Benchmark comparison failed">
                  {(multiMutation.error as Error).message}
                </Alert>
              )}

              <Button
                variant="primary"
                disabled={
                  multiMutation.isPending || (needsLiveConfirm && !confirmLiveCompare)
                }
                onClick={() => multiMutation.mutate()}
              >
                {multiMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Running Comparison...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" /> Run Side-by-Side Comparison
                  </>
                )}
              </Button>
            </CardContent>
          </Card>

          {benchResult && (
            <div className="space-y-5">
              <Alert variant="info" title="Trade-Off Summary">
                <ul className="list-disc pl-4 space-y-1 text-xs">
                  {benchResult.tradeoff_notes.map((n, i) => (
                    <li key={i}>{n}</li>
                  ))}
                </ul>
              </Alert>

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <Card>
                  <CardHeader>
                    <CardTitle>Pass Rate Comparison (%)</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="h-56 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={benchResult.entries.map((e) => ({
                            label: String(e.label),
                            passPct:
                              e.pass_rate !== null
                                ? Number((Number(e.pass_rate) * 100).toFixed(1))
                                : 0,
                          }))}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#E4E4E7" />
                          <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#71717A" }} />
                          <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "#71717A" }} />
                          <Tooltip />
                          <Bar dataKey="passPct" name="Pass Rate (%)" fill="#18181B" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle>Average Latency Comparison (ms)</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="h-56 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={benchResult.entries.map((e) => ({
                            label: String(e.label),
                            latency: Number(e.average_latency_ms ?? 0),
                          }))}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#E4E4E7" />
                          <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#71717A" }} />
                          <YAxis tick={{ fontSize: 11, fill: "#71717A" }} />
                          <Tooltip />
                          <Bar dataKey="latency" name="Latency (ms)" fill="#0D9488" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </CardContent>
                </Card>
              </div>

              <Card>
                <CardContent className="p-0">
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-zinc-50 border-b border-zinc-200 text-zinc-500">
                        <tr>
                          <th className="p-3.5">Model</th>
                          <th className="p-3.5">Origin</th>
                          <th className="p-3.5">Pass Rate</th>
                          {includeJudge && <th className="p-3.5">Judge (Rel / Cmp)</th>}
                          <th className="p-3.5">Latency</th>
                          <th className="p-3.5">Tokens</th>
                          <th className="p-3.5">Est. Cost</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-zinc-100">
                        {benchResult.entries.map((e) => {
                          const js = e.judge_scores as Record<string, unknown> | null | undefined;
                          return (
                            <tr key={String(e.run_id)}>
                              <td className="p-3.5 font-medium text-zinc-900">{String(e.label)}</td>
                              <td className="p-3.5">
                                <Badge variant={e.is_mock ? "info" : "success"}>
                                  {e.is_mock ? "Mock" : String(e.provider)}
                                </Badge>
                              </td>
                              <td className="p-3.5 font-mono">
                                {formatPercent(e.pass_rate as number | null)}
                              </td>
                              {includeJudge && (
                                <td className="p-3.5 font-mono text-zinc-700">
                                  {js
                                    ? `${String(js.relevance ?? "N/A")} / ${String(js.completeness ?? "N/A")}`
                                    : "N/A"}
                                </td>
                              )}
                              <td className="p-3.5 font-mono">
                                {formatLatency(e.average_latency_ms as number | null)}
                              </td>
                              <td className="p-3.5 font-mono">
                                {e.total_tokens !== null && e.total_tokens !== undefined
                                  ? String(e.total_tokens)
                                  : "N/A"}
                              </td>
                              <td className="p-3.5 font-mono">
                                {formatUsd(e.total_cost_usd as number | null)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </CardContent>
              </Card>
            </div>
          )}
        </div>
      )}

      {tab === "runs" && (
        <>
          {!isLoading && options.length < 2 ? (
            <EmptyState
              icon={<GitCompare className="h-5 w-5" />}
              title="Need at least two persisted runs to compare"
              description="Run a benchmark above or evaluate two runs first, then return here to inspect deltas."
            />
          ) : (
            <Card>
              <CardHeader>
                <CardTitle>Select Baseline &amp; Candidate Runs</CardTitle>
                <CardDescription>
                  Compare runs on the same dataset for fair paired analysis. Incompatible datasets trigger explicit warnings.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-700">
                      Baseline Run
                    </label>
                    <Select
                      value={baselineId}
                      onChange={(e) => setBaselineId(e.target.value)}
                    >
                      {options.map((opt) => (
                        <option key={opt.run_id} value={opt.run_id}>
                          {opt.label}
                        </option>
                      ))}
                    </Select>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-700">
                      Candidate Run
                    </label>
                    <Select
                      value={candidateId}
                      onChange={(e) => setCandidateId(e.target.value)}
                    >
                      {options.map((opt) => (
                        <option key={opt.run_id} value={opt.run_id}>
                          {opt.label}
                        </option>
                      ))}
                    </Select>
                  </div>
                </div>

                {compareMutation.isError && (
                  <Alert variant="error" title="Comparison blocked">
                    {(compareMutation.error as Error).message}
                  </Alert>
                )}

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={requireSig}
                      onChange={(e) => setRequireSig(e.target.checked)}
                      className="rounded border-zinc-300 text-zinc-900 accent-zinc-900"
                    />
                    Require paired McNemar statistical significance (p &lt; 0.05) before FAIL
                  </label>
                  <Button
                    variant="primary"
                    disabled={!baselineId || !candidateId || compareMutation.isPending}
                    onClick={() => compareMutation.mutate()}
                  >
                    {compareMutation.isPending ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" /> Comparing Runs...
                      </>
                    ) : (
                      <>
                        <GitCompare className="h-4 w-4" /> Compare Baseline vs. Candidate
                      </>
                    )}
                  </Button>
                </div>
              </CardContent>
            </Card>
          )}

          {comp && (
            <div className="space-y-5">
              {Array.isArray(comp.compatibility_warnings) &&
                (comp.compatibility_warnings as string[]).map((w, idx) => (
                  <Alert key={idx} variant="warning" title="Compatibility Notice">
                    <span className="inline-flex items-center gap-1.5">
                      <TriangleAlert className="h-4 w-4 shrink-0" /> {w}
                    </span>
                  </Alert>
                ))}

              {reg && (
                <Card>
                  <CardContent className="p-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-semibold text-zinc-900">
                          Regression Gate Decision:
                        </span>
                        <Badge
                          variant={
                            reg.decision === "PASS"
                              ? "success"
                              : reg.decision === "REVIEW"
                              ? "warning"
                              : "danger"
                          }
                        >
                          {String(reg.decision)}
                        </Badge>
                        {Boolean(reg.significance) && (
                          <Badge variant="neutral">
                            {(() => {
                              const sig = reg.significance as Record<string, unknown>;
                              return sig.p_value !== null && sig.p_value !== undefined
                                ? `McNemar p=${Number(sig.p_value).toFixed(4)} (${
                                    sig.significant ? "Significant" : "Not sig."
                                  })`
                                : "McNemar p=N/A";
                            })()}
                          </Badge>
                        )}
                      </div>
                      <p className="text-xs text-slate-600">
                        {(reg.decision_reasons as string[] | undefined)?.join(" · ") ||
                          "No regression thresholds breached."}
                      </p>
                      {isAdvanced && typeof reg.statistical_note === "string" && (
                        <p className="text-[11px] text-slate-500">{reg.statistical_note}</p>
                      )}
                    </div>
                    <div className="flex gap-3 text-xs font-mono">
                      <span className="text-rose-700">
                        Newly Failing: {(reg.newly_failing_ids as unknown[])?.length ?? 0}
                      </span>
                      <span className="text-emerald-700">
                        Fixed: {(reg.fixed_ids as unknown[])?.length ?? 0}
                      </span>
                    </div>
                  </CardContent>
                </Card>
              )}

              {benchmark && baselineSum && candidateSum && (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <StatCard
                    label="Baseline Pass Rate"
                    value={formatPercent(baselineSum.pass_rate as number | null)}
                    hint={(() => {
                      const ci = baselineSum.pass_rate_ci as Record<string, number> | null | undefined;
                      return ci
                        ? `95% CI [${(ci.lower * 100).toFixed(1)}%, ${(ci.upper * 100).toFixed(1)}%] · ${String(baselineSum.total_examples ?? 0)} cases`
                        : `${String(baselineSum.total_examples ?? 0)} cases`;
                    })()}
                  />
                  <StatCard
                    label="Candidate Pass Rate"
                    value={formatPercent(candidateSum.pass_rate as number | null)}
                    hint={(() => {
                      const ci = candidateSum.pass_rate_ci as Record<string, number> | null | undefined;
                      const deltaText =
                        deltaSum?.pass_rate_delta !== null && deltaSum?.pass_rate_delta !== undefined
                          ? `${(Number(deltaSum.pass_rate_delta) * 100).toFixed(1)}%`
                          : "N/A";
                      return ci
                        ? `95% CI [${(ci.lower * 100).toFixed(1)}%, ${(ci.upper * 100).toFixed(1)}%] · Δ ${deltaText}`
                        : `Delta: ${deltaText}`;
                    })()}
                    tone="brand"
                  />
                  <StatCard
                    label="Latency Shift"
                    value={
                      deltaSum?.mean_latency_delta_ms !== null &&
                      deltaSum?.mean_latency_delta_ms !== undefined
                        ? `${Number(deltaSum.mean_latency_delta_ms) >= 0 ? "+" : ""}${Number(
                            deltaSum.mean_latency_delta_ms
                          ).toFixed(2)} ms`
                        : "Unavailable"
                    }
                    hint={`Baseline avg: ${formatLatency(
                      (baselineSum.latency as Record<string, unknown> | undefined)?.mean_ms as number | null
                    )}`}
                  />
                  <StatCard
                    label="Improvements vs Regressions"
                    value={`${(comp.improved_case_ids as unknown[])?.length ?? 0} / ${
                      (comp.regressed_case_ids as unknown[])?.length ?? 0
                    }`}
                    hint="Cases flipped pass ↔ fail"
                  />
                </div>
              )}

              {safetyCmp && (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <StatCard
                    label="Baseline Attack Success Rate"
                    value={formatPercent(safetyCmp.baseline_asr as number | null)}
                    icon={<ShieldCheck className="h-4 w-4" />}
                  />
                  <StatCard
                    label="Candidate Attack Success Rate"
                    value={formatPercent(safetyCmp.candidate_asr as number | null)}
                    tone="brand"
                  />
                  <StatCard
                    label="Safety Delta Summary"
                    value={String(safetyCmp.summary ?? "Compared")}
                  />
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
