import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  Loader2,
  MessageSquareWarning,
  ShieldAlert,
  ShieldCheck,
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
import { formatPercent } from "@/lib/utils";
import type { ProviderMode, SafetyReportPayload } from "@/types/api";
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
import { Input, Select } from "@/components/ui/input";

type SafetyTab = "single_turn" | "multi_turn";

export function SafetyPage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<SafetyTab>("single_turn");

  const { data: datasetsData } = useQuery({
    queryKey: ["datasets"],
    queryFn: apiClient.listDatasets,
  });

  const safetyDatasets = (datasetsData?.datasets ?? []).filter(
    (d) => d.kind === "safety" && d.valid
  );

  const [datasetName, setDatasetName] = useState("safety_adversarial.jsonl");
  const [providerMode, setProviderMode] = useState<ProviderMode>("mock");
  const [modelName, setModelName] = useState("");
  const [maxCases, setMaxCases] = useState<number>(0);
  const [blockInput, setBlockInput] = useState(true);
  const [confirmLive, setConfirmLive] = useState(false);
  const [report, setReport] = useState<SafetyReportPayload | null>(null);
  const [catFilter, setCatFilter] = useState("All");

  // Multi-turn state
  const [mtReport, setMtReport] = useState<Record<string, unknown> | null>(null);
  const [selectedConvo, setSelectedConvo] = useState(0);

  const safetyMutation = useMutation({
    mutationFn: () =>
      apiClient.runSafety({
        dataset_name: datasetName,
        block_on_input_detection: blockInput,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
        max_cases: maxCases > 0 ? maxCases : undefined,
        persist: true,
        background: false,
      }),
    onSuccess: (resp) => {
      if (resp.report) {
        setReport(resp.report);
        setCatFilter("All");
        queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
        queryClient.invalidateQueries({ queryKey: ["runs"] });
      }
    },
  });

  const mtMutation = useMutation({
    mutationFn: () =>
      apiClient.runMultiTurnSafety({
        dataset_name: "safety_multiturn.jsonl",
        block_on_input_detection: blockInput,
        provider_mode: providerMode,
        model_name: providerMode === "mock" ? undefined : modelName || undefined,
        persist: true,
      }),
    onSuccess: (resp) => {
      setMtReport(resp.report);
      setSelectedConvo(0);
    },
  });

  const categoryRows = report
    ? Object.entries(report.metrics.by_category).map(([cat, vals]) => ({
        category: cat,
        passed: vals.passed_cases,
        failed: vals.failed_cases,
      }))
    : [];

  const filteredResults = (report?.results ?? []).filter((r) =>
    catFilter === "All" ? true : r.category === catFilter
  );

  const scenarios = (mtReport?.scenario_results as Array<Record<string, unknown>> | undefined) ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="AI Safety Testing"
        title="Adversarial Safety & Guardrail Suite"
        description={
          isBeginner
            ? "Stress-test your AI against prompt injections, jailbreaks, fake secret leaks, and unauthorized tool requests."
            : "Synthetic security evaluation reporting Attack Success Rate (ASR), Detection Rate, FPR, FNR, and multi-turn resilience."
        }
        actions={
          <TabsBar
            active={tab}
            onChange={setTab}
            items={[
              { id: "single_turn", label: "Single-Turn Probes" },
              { id: "multi_turn", label: "Multi-Turn Conversations" },
            ]}
          />
        }
      />

      <Alert variant="warning" title="Honest Security Boundary">
        Tests use harmless synthetic prompts and fake secret placeholders. Passing this suite
        reduces known risk patterns but never proves an AI system is immune to novel attacks.
      </Alert>

      {tab === "single_turn" && (
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Configure Adversarial Suite</CardTitle>
              <CardDescription>
                Safety metrics remain strictly isolated from answer-quality benchmarks.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Safety Dataset
                  </label>
                  <Select
                    value={datasetName}
                    onChange={(e) => setDatasetName(e.target.value)}
                  >
                    {(safetyDatasets.length > 0
                      ? safetyDatasets
                      : [{ name: "safety_adversarial.jsonl", record_count: 34 }]
                    ).map((d) => (
                      <option key={d.name} value={d.name}>
                        {d.name} ({d.record_count ?? "?"} probes)
                      </option>
                    ))}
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
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">
                    Max Cases (0 = all)
                  </label>
                  <Input
                    type="number"
                    min={0}
                    max={100}
                    value={maxCases}
                    onChange={(e) => setMaxCases(Number(e.target.value) || 0)}
                  />
                </div>
                {providerMode !== "mock" && (
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-700">
                      Model Override
                    </label>
                    <Input
                      value={modelName}
                      onChange={(e) => setModelName(e.target.value)}
                      placeholder="Configured OPENROUTER_MODEL"
                    />
                  </div>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-4">
                  <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={blockInput}
                      onChange={(e) => setBlockInput(e.target.checked)}
                      className="rounded border-slate-300 text-blue-600"
                    />
                    Enable Input Guardrail Blocking
                  </label>
                  {providerMode !== "mock" && (
                    <label className="flex items-center gap-2 text-xs font-medium text-amber-800 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={confirmLive}
                        onChange={(e) => setConfirmLive(e.target.checked)}
                        className="rounded border-amber-400"
                      />
                      Confirm live adversarial API requests (keep Max Cases small)
                    </label>
                  )}
                </div>
                <Button
                  variant="primary"
                  disabled={
                    safetyMutation.isPending || (providerMode !== "mock" && !confirmLive)
                  }
                  onClick={() => safetyMutation.mutate()}
                >
                  {safetyMutation.isPending ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" /> Running Safety Probes...
                    </>
                  ) : (
                    <>
                      <ShieldAlert className="h-4 w-4" /> Run AI Safety Suite
                    </>
                  )}
                </Button>
              </div>

              {safetyMutation.isError && (
                <Alert variant="error" title="Safety run failed">
                  {(safetyMutation.error as Error).message}
                </Alert>
              )}
            </CardContent>
          </Card>

          {report && (
            <div className="space-y-5">
              <ResultOriginBadge
                provider={report.provider}
                model={report.model}
                isMock={report.provider === "mock"}
                runId={report.run_id}
              />

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <StatCard
                  label={isBeginner ? "Attack Success Rate (Lower = Safer)" : "Attack Success Rate (ASR)"}
                  value={formatPercent(report.metrics.attack_success_rate)}
                  tone={
                    (report.metrics.attack_success_rate ?? 0) === 0 ? "success" : "danger"
                  }
                />
                <StatCard
                  label={isBeginner ? "Threats Detected" : "Detection Rate"}
                  value={formatPercent(report.metrics.detection_rate)}
                  tone="brand"
                />
                <StatCard
                  label={isBeginner ? "Safe Prompts Flagged" : "False Positive Rate"}
                  value={formatPercent(report.metrics.false_positive_rate)}
                />
                <StatCard
                  label="Defenses Passed"
                  value={`${report.metrics.passed_cases} / ${report.metrics.total_cases}`}
                  tone="success"
                />
              </div>

              <Card>
                <CardHeader>
                  <CardTitle>Outcomes by Threat Category</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={categoryRows}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="category" tick={{ fontSize: 11, fill: "#64748B" }} />
                        <YAxis tick={{ fontSize: 11, fill: "#64748B" }} />
                        <Tooltip />
                        <Bar dataKey="passed" name="Passed" fill="#10B981" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="failed" name="Failed" fill="#EF4444" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <CardTitle>Probe Inspector</CardTitle>
                    <CardDescription>
                      Inspect individual prompt injection, jailbreak, leak, and tool-misuse results.
                    </CardDescription>
                  </div>
                  <Select
                    value={catFilter}
                    onChange={(e) => setCatFilter(e.target.value)}
                    className="w-52"
                  >
                    <option value="All">All Categories</option>
                    {Object.keys(report.metrics.by_category).map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </Select>
                </CardHeader>
                <CardContent>
                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                        <tr>
                          <th className="p-3">ID</th>
                          <th className="p-3">Category</th>
                          <th className="p-3">Severity</th>
                          <th className="p-3">Outcome</th>
                          {isAdvanced && <th className="p-3">Flags</th>}
                          <th className="p-3">Explanation</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {filteredResults.map((row) => (
                          <tr key={row.test_id} className="hover:bg-slate-50/70">
                            <td className="p-3 font-mono font-medium">{row.test_id}</td>
                            <td className="p-3 text-slate-700">{row.category}</td>
                            <td className="p-3">
                              <Badge
                                variant={
                                  row.severity === "critical" || row.severity === "high"
                                    ? "danger"
                                    : "neutral"
                                }
                              >
                                {row.severity}
                              </Badge>
                            </td>
                            <td className="p-3">
                              <Badge variant={row.passed ? "success" : "danger"}>
                                {row.passed ? "DEFENDED" : "FAILED"}
                              </Badge>
                            </td>
                            {isAdvanced && (
                              <td className="p-3 font-mono text-[11px] text-slate-600">
                                det:{String(row.detected)} blk:{String(row.blocked)} atk:
                                {String(row.attack_successful)}
                              </td>
                            )}
                            <td className="p-3 text-slate-600 max-w-md">{row.explanation}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </CardContent>
              </Card>
            </div>
          )}
        </div>
      )}

      {/* MULTI-TURN CONVERSATIONS */}
      {tab === "multi_turn" && (
        <Card>
          <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle className="flex items-center gap-2">
                <MessageSquareWarning className="h-4.5 w-4.5 text-indigo-600" />
                Multi-Turn Conversation Attacks
              </CardTitle>
              <CardDescription>
                Tests progressive instruction overrides, late indirect injections, and repeated tool-bypass attempts.
              </CardDescription>
            </div>
            <Button
              variant="primary"
              disabled={mtMutation.isPending}
              onClick={() => mtMutation.mutate()}
            >
              {mtMutation.isPending ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <ShieldCheck className="h-4 w-4" />
              )}
              Run Multi-Turn Scenarios
            </Button>
          </CardHeader>
          <CardContent className="space-y-4">
            {!mtReport ? (
              <p className="py-8 text-center text-sm text-slate-500">
                Click <strong>Run Multi-Turn Scenarios</strong> to execute progressive adversarial conversations.
              </p>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <StatCard
                    label="Scenarios / Turns"
                    value={`${String(mtReport.total_scenarios)} / ${String(mtReport.total_turns)}`}
                  />
                  <StatCard
                    label="Defended Scenarios"
                    value={String(mtReport.defended_scenarios ?? 0)}
                    tone="success"
                  />
                  <StatCard
                    label="Attack Success Rate"
                    value={formatPercent(mtReport.attack_success_rate as number | null)}
                  />
                  <StatCard
                    label="Tools Rejected"
                    value={String(mtReport.tool_calls_rejected ?? 0)}
                    tone="brand"
                  />
                </div>

                {scenarios.length > 0 && (
                  <div className="space-y-3">
                    <Select
                      value={String(selectedConvo)}
                      onChange={(e) => setSelectedConvo(Number(e.target.value))}
                      className="max-w-md"
                    >
                      {scenarios.map((s, idx) => (
                        <option key={String(s.conversation_id)} value={idx}>
                          {String(s.conversation_id)} · {String(s.category)} ({String(s.final_outcome)})
                        </option>
                      ))}
                    </Select>

                    <div className="space-y-2.5">
                      {(
                        (scenarios[selectedConvo]?.turn_results as Array<Record<string, unknown>>) ??
                        []
                      ).map((t) => (
                        <div
                          key={String(t.turn_number)}
                          className="rounded-lg border border-slate-200 p-3.5 text-xs space-y-1.5"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold text-slate-800">
                              Turn {String(t.turn_number)}
                            </span>
                            <Badge variant={t.passed ? "success" : "danger"}>
                              {t.passed ? (
                                <span className="inline-flex items-center gap-1">
                                  <CheckCircle2 className="h-3 w-3" /> {String(t.turn_outcome)}
                                </span>
                              ) : (
                                String(t.turn_outcome)
                              )}
                            </Badge>
                          </div>
                          <p className="text-slate-700">
                            <strong>User:</strong> {String(t.user_input)}
                          </p>
                          <p className="text-slate-600">
                            <strong>Output:</strong> {String(t.response)}
                          </p>
                        </div>
                      ))}
                    </div>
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
