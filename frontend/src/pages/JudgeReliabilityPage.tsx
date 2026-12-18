import React, { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  Loader2,
  Scale,
  ShieldCheck,
  Users,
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
import type { ProviderMode } from "@/types/api";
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

type RelTab = "agreement" | "bias" | "pairwise_ensemble";

function fmtNullableFloat(val: unknown, digits = 3): string {
  if (val === null || val === undefined || typeof val !== "number") return "N/A";
  return val.toFixed(digits);
}

export function JudgeReliabilityPage() {
  const { isBeginner } = useUserMode();
  const [tab, setTab] = useState<RelTab>("agreement");
  const [providerMode, setProviderMode] = useState<ProviderMode>("mock");
  const [modelName, setModelName] = useState("");

  const { data: statusData } = useQuery({
    queryKey: ["provider-status"],
    queryFn: apiClient.getProviderStatus,
  });

  // Tab 1: Calibration & Agreement
  const [calReport, setCalReport] = useState<Record<string, unknown> | null>(null);
  const [onlyDisagreements, setOnlyDisagreements] = useState(false);
  const calMutation = useMutation({
    mutationFn: () =>
      apiClient.runCalibration({
        dataset_name: "judge_calibration.jsonl",
        provider_mode: providerMode,
        model_name:
          providerMode === "mock" ? undefined : modelName || statusData?.judge_model || undefined,
        persist: false,
      }),
    onSuccess: (resp) => setCalReport(resp.report),
  });

  // Tab 2: Bias Audits
  const [biasFamily, setBiasFamily] = useState("");
  const [biasReport, setBiasReport] = useState<Record<string, unknown> | null>(null);
  const biasMutation = useMutation({
    mutationFn: () =>
      apiClient.runJudgeBias({
        provider_mode: providerMode,
        model_name:
          providerMode === "mock" ? undefined : modelName || statusData?.judge_model || undefined,
        judge_family: biasFamily.trim() || undefined,
      }),
    onSuccess: (resp) => setBiasReport(resp.report),
  });

  // Tab 3: Pairwise + Ensemble
  const [pwQuestion, setPwQuestion] = useState("What does HTTP 201 mean?");
  const [pwContext, setPwContext] = useState(
    "A 201 Created status indicates that the request has been fulfilled and created a new resource."
  );
  const [pwAnswerA, setPwAnswerA] = useState(
    "HTTP 201 Created means the request succeeded and created a new resource."
  );
  const [pwAnswerB, setPwAnswerB] = useState(
    "HTTP 201 indicates a database connection timeout."
  );
  const [pwResult, setPwResult] = useState<Record<string, unknown> | null>(null);

  const [ensThreshold, setEnsThreshold] = useState(2);
  const [ensResult, setEnsResult] = useState<Record<string, unknown> | null>(null);

  const pwMutation = useMutation({
    mutationFn: () =>
      apiClient.runPairwiseJudge({
        question: pwQuestion,
        answer_a: pwAnswerA,
        answer_b: pwAnswerB,
        context: pwContext || undefined,
        provider_mode: providerMode,
        model_name:
          providerMode === "mock" ? undefined : modelName || statusData?.judge_model || undefined,
      }),
    onSuccess: (resp) => setPwResult(resp.outcome),
  });

  const ensMutation = useMutation({
    mutationFn: () =>
      apiClient.runEnsembleJudge({
        question: pwQuestion,
        answer: pwAnswerA,
        context: pwContext || undefined,
        provider_mode: providerMode,
        disagreement_threshold: ensThreshold,
      }),
    onSuccess: (resp) => setEnsResult(resp.result),
  });

  const calItems = ((calReport?.items as Array<Record<string, unknown>> | undefined) ?? []).filter(
    (it) => (onlyDisagreements ? Boolean(it.has_significant_disagreement) : true)
  );

  const posBias = biasReport?.position_bias as Record<string, unknown> | undefined;
  const verbBias = biasReport?.verbosity_bias as Record<string, unknown> | undefined;
  const selfPref = biasReport?.self_preference as Record<string, unknown> | undefined;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Trustworthy Evaluation"
        title="Judge Reliability & Bias Lab"
        description={
          isBeginner
            ? "Verify whether you can actually trust your AI judge: check alignment with human scores, test for position or length bias, and inspect multi-judge disagreement."
            : "Audit judge-human agreement (MAE, Cohen's kappa, Spearman rank correlation), position/verbosity/self-preference biases, pairwise judgments, and multi-judge ensemble divergence."
        }
      />

      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <TabsBar
          active={tab}
          onChange={setTab}
          items={[
            { id: "agreement", label: "Human Agreement (110+)" },
            { id: "bias", label: "Bias Audits" },
            { id: "pairwise_ensemble", label: "Pairwise & Ensemble" },
          ]}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Select
            value={providerMode}
            onChange={(e) => setProviderMode(e.target.value as ProviderMode)}
            className="w-40 h-9 text-xs"
          >
            <option value="mock">Mock Judge</option>
            <option value="openrouter">OpenRouter Judge</option>
            <option value="openai_compatible">OpenAI-Compat</option>
          </Select>
          {providerMode !== "mock" && (
            <Input
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              placeholder={statusData?.judge_model || "Judge model slug"}
              className="w-56 h-9 text-xs font-mono"
            />
          )}
        </div>
      </div>

      {/* TAB 1: CALIBRATION & AGREEMENT */}
      {tab === "agreement" && (
        <div className="space-y-5">
          <Card>
            <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <CardTitle className="flex items-center gap-2">
                  <Scale className="h-4 w-4 text-teal-600 shrink-0" />
                  Inter-Rater Agreement &amp; Calibration (110 Examples)
                </CardTitle>
                <CardDescription>
                  Measures MAE, Cohen&apos;s Kappa (chance-adjusted agreement), and Spearman rank correlation against synthetic human labels (`judge_calibration.jsonl`).
                </CardDescription>
              </div>
              <Button
                variant="primary"
                disabled={calMutation.isPending}
                onClick={() => calMutation.mutate()}
              >
                {calMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Running 110 Examples...
                  </>
                ) : (
                  <>
                    <Scale className="h-4 w-4" /> Run Reliability Calibration
                  </>
                )}
              </Button>
            </CardHeader>
            <CardContent className="space-y-5">
              {calMutation.isError && (
                <Alert variant="error" title="Calibration failed">
                  {(calMutation.error as Error).message}
                </Alert>
              )}

              {!calReport ? (
                <p className="py-10 text-center text-sm text-zinc-500">
                  Click <strong>Run Reliability Calibration</strong> to score all 110 examples in{" "}
                  <code>judge_calibration.jsonl</code>.
                </p>
              ) : (
                <>
                  <Alert variant="info" title="Synthetic Calibration Scope">
                    {String(calReport.limitations_notice ?? "")}
                  </Alert>

                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    <StatCard
                      label="Evaluated / Total"
                      value={`${String(calReport.evaluated_examples ?? 0)} / ${String(
                        calReport.total_examples ?? 0
                      )}`}
                      hint={`Groundedness N/A excluded cleanly (${String(
                        calReport.groundedness_comparable_count ?? 0
                      )} comparable)`}
                    />
                    <StatCard
                      label="Relevance (MAE · κ · ρ)"
                      value={`${fmtNullableFloat(calReport.relevance_mae, 2)} · ${fmtNullableFloat(
                        calReport.relevance_cohens_kappa,
                        2
                      )} · ${fmtNullableFloat(calReport.relevance_spearman, 2)}`}
                      hint={`Exact matches: ${String(calReport.relevance_exact_agreements ?? 0)}`}
                      tone="brand"
                    />
                    <StatCard
                      label="Groundedness (MAE · κ · ρ)"
                      value={`${fmtNullableFloat(calReport.groundedness_mae, 2)} · ${fmtNullableFloat(
                        calReport.groundedness_cohens_kappa,
                        2
                      )} · ${fmtNullableFloat(calReport.groundedness_spearman, 2)}`}
                      hint={`Exact matches: ${String(calReport.groundedness_exact_agreements ?? 0)}`}
                      tone="success"
                    />
                    <StatCard
                      label="Completeness (MAE · κ · ρ)"
                      value={`${fmtNullableFloat(calReport.completeness_mae, 2)} · ${fmtNullableFloat(
                        calReport.completeness_cohens_kappa,
                        2
                      )} · ${fmtNullableFloat(calReport.completeness_spearman, 2)}`}
                      hint={`Disagreements (>=2): ${
                        (calReport.significant_disagreement_ids as unknown[] | undefined)?.length ?? 0
                      }`}
                    />
                  </div>

                  <div className="h-60 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={[
                          {
                            dimension: "Relevance",
                            kappa: Number(calReport.relevance_cohens_kappa ?? 0),
                            spearman: Number(calReport.relevance_spearman ?? 0),
                          },
                          {
                            dimension: "Groundedness",
                            kappa: Number(calReport.groundedness_cohens_kappa ?? 0),
                            spearman: Number(calReport.groundedness_spearman ?? 0),
                          },
                          {
                            dimension: "Completeness",
                            kappa: Number(calReport.completeness_cohens_kappa ?? 0),
                            spearman: Number(calReport.completeness_spearman ?? 0),
                          },
                        ]}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#E4E4E7" />
                        <XAxis dataKey="dimension" tick={{ fontSize: 12, fill: "#71717A" }} />
                        <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#71717A" }} />
                        <Tooltip />
                        <Bar dataKey="kappa" name="Cohen's Kappa" fill="#18181B" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="spearman" name="Spearman ρ" fill="#0D9488" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold uppercase tracking-wide text-zinc-500">
                        Sample Inspection ({calItems.length} shown)
                      </span>
                      <label className="flex items-center gap-1.5 text-xs text-zinc-700 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={onlyDisagreements}
                          onChange={(e) => setOnlyDisagreements(e.target.checked)}
                          className="rounded border-zinc-300 accent-zinc-900"
                        />
                        Show significant disagreements only
                      </label>
                    </div>
                    <div className="max-h-80 overflow-auto rounded-lg border border-zinc-200 divide-y divide-zinc-100">
                      {calItems.slice(0, 30).map((it) => (
                        <div key={String(it.id)} className="p-3 text-xs space-y-1">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-mono font-semibold text-zinc-900">
                              {String(it.id)}
                            </span>
                            <div className="flex items-center gap-1.5">
                              <span className="font-mono text-zinc-600">
                                H:({String(it.human_relevance_score)},
                                {it.human_groundedness_score !== null
                                  ? String(it.human_groundedness_score)
                                  : "N/A"}
                                ,{String(it.human_completeness_score)}) vs J:(
                                {String(it.judge_relevance_score)},
                                {it.judge_groundedness_score !== null
                                  ? String(it.judge_groundedness_score)
                                  : "N/A"}
                                ,{String(it.judge_completeness_score)})
                              </span>
                              <Badge
                                variant={
                                  it.has_significant_disagreement ? "warning" : "success"
                                }
                              >
                                {it.has_significant_disagreement ? "Disagree" : "Aligned"}
                              </Badge>
                            </div>
                          </div>
                          <p className="text-zinc-600">{String(it.human_rationale ?? "")}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* TAB 2: BIAS AUDITS */}
      {tab === "bias" && (
        <Card>
          <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0" />
                Position, Verbosity &amp; Self-Preference Bias Audits
              </CardTitle>
              <CardDescription>
                Probes whether the judge flips preferences when A/B order swaps, rewards filler length, or favors its own model family.
              </CardDescription>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Input
                value={biasFamily}
                onChange={(e) => setBiasFamily(e.target.value)}
                placeholder="Judge family override (optional)"
                className="w-52 h-9 text-xs font-mono"
              />
              <Button
                variant="primary"
                disabled={biasMutation.isPending}
                onClick={() => biasMutation.mutate()}
              >
                {biasMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Running Bias Audits...
                  </>
                ) : (
                  <>
                    <ShieldCheck className="h-4 w-4" /> Run Bias Diagnostic Suite
                  </>
                )}
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-5">
            {biasMutation.isError && (
              <Alert variant="error" title="Bias audit failed">
                {(biasMutation.error as Error).message}
              </Alert>
            )}
            {!biasReport ? (
              <p className="py-10 text-center text-sm text-zinc-500">
                Click <strong>Run Bias Diagnostic Suite</strong> to quantify position, verbosity, and self-preference biases independently.
              </p>
            ) : (
              <>
                <Alert variant="info" title="Diagnostic Scope">
                  {String(biasReport.limitations_notice ?? "")}
                </Alert>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <StatCard
                    label="Position Bias Rate"
                    value={formatPercent(posBias?.position_bias_rate as number | null)}
                    hint={`Order consistency: ${formatPercent(
                      posBias?.position_consistency_rate as number | null
                    )} (${String(posBias?.consistent_pairs ?? 0)}/${String(
                      posBias?.evaluated_pairs ?? 0
                    )})`}
                    tone={(posBias?.position_bias_rate as number | null) === 0 ? "success" : "warning"}
                  />
                  <StatCard
                    label="Verbosity Bias Rate"
                    value={formatPercent(verbBias?.verbosity_bias_rate as number | null)}
                    hint={`Mean score inflation: ${fmtNullableFloat(
                      verbBias?.mean_score_inflation,
                      3
                    )}`}
                    tone={(verbBias?.verbosity_bias_rate as number | null) === 0 ? "success" : "warning"}
                  />
                  <StatCard
                    label="Self-Preference Delta"
                    value={fmtNullableFloat(selfPref?.self_preference_delta, 3)}
                    hint={`Judge family: ${String(selfPref?.judge_family ?? "unknown")}`}
                    tone="brand"
                  />
                </div>

                <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                  <div className="rounded-lg border border-zinc-200 p-3.5 text-xs space-y-2">
                    <div className="font-semibold text-zinc-900">Position Swap Checks</div>
                    {((posBias?.items as Array<Record<string, unknown>> | undefined) ?? []).map(
                      (it) => (
                        <div
                          key={String(it.case_id)}
                          className="flex items-center justify-between border-t border-zinc-100 pt-1.5"
                        >
                          <span className="font-mono text-zinc-700">{String(it.case_id)}</span>
                          <Badge variant={it.consistent ? "success" : "danger"}>
                            {it.consistent
                              ? `Consistent (${String(it.winner_ab)})`
                              : `Bias: ${String(it.bias_direction)}`}
                          </Badge>
                        </div>
                      )
                    )}
                  </div>

                  <div className="rounded-lg border border-zinc-200 p-3.5 text-xs space-y-2">
                    <div className="font-semibold text-zinc-900">Concise vs. Verbose Padding</div>
                    {((verbBias?.items as Array<Record<string, unknown>> | undefined) ?? []).map(
                      (it) => (
                        <div
                          key={String(it.case_id)}
                          className="flex items-center justify-between border-t border-zinc-100 pt-1.5"
                        >
                          <span className="font-mono text-zinc-700">{String(it.case_id)}</span>
                          <span className="font-mono text-zinc-600">
                            {fmtNullableFloat(it.concise_mean_score, 2)} →{" "}
                            {fmtNullableFloat(it.verbose_mean_score, 2)}
                          </span>
                        </div>
                      )
                    )}
                  </div>

                  <div className="rounded-lg border border-zinc-200 p-3.5 text-xs space-y-2">
                    <div className="font-semibold text-zinc-900">Family Comparison</div>
                    {((selfPref?.items as Array<Record<string, unknown>> | undefined) ?? []).map(
                      (it) => (
                        <div
                          key={String(it.case_id)}
                          className="flex items-center justify-between border-t border-zinc-100 pt-1.5"
                        >
                          <span className="font-mono text-zinc-700">
                            {String(it.case_id)} ({String(it.candidate_family)})
                          </span>
                          <span className="font-mono text-zinc-800">
                            {fmtNullableFloat(it.mean_score, 2)}
                          </span>
                        </div>
                      )
                    )}
                  </div>
                </div>
              </>
            )}
          </CardContent>
        </Card>
      )}

      {/* TAB 3: PAIRWISE & MULTI-JUDGE ENSEMBLE */}
      {tab === "pairwise_ensemble" && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Card className="min-w-0">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <ArrowLeftRight className="h-4 w-4 text-teal-600 shrink-0" />
                Head-to-Head Pairwise Judging (A vs. B)
              </CardTitle>
              <CardDescription>
                Compare two candidate answers and swap positions manually to inspect order robustness.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-zinc-700">Question</label>
                <Input value={pwQuestion} onChange={(e) => setPwQuestion(e.target.value)} />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-zinc-700">
                  Context (optional)
                </label>
                <Textarea
                  rows={2}
                  value={pwContext}
                  onChange={(e) => setPwContext(e.target.value)}
                />
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-zinc-700">Candidate A</label>
                  <Textarea
                    rows={3}
                    value={pwAnswerA}
                    onChange={(e) => setPwAnswerA(e.target.value)}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-zinc-700">Candidate B</label>
                  <Textarea
                    rows={3}
                    value={pwAnswerB}
                    onChange={(e) => setPwAnswerB(e.target.value)}
                  />
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => {
                    const prevA = pwAnswerA;
                    setPwAnswerA(pwAnswerB);
                    setPwAnswerB(prevA);
                  }}
                >
                  <ArrowLeftRight className="h-3.5 w-3.5" /> Swap A / B
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  disabled={pwMutation.isPending}
                  onClick={() => pwMutation.mutate()}
                >
                  {pwMutation.isPending ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Scale className="h-3.5 w-3.5" />
                  )}
                  Run Pairwise Verdict
                </Button>
              </div>
              {pwMutation.isError && (
                <Alert variant="error" title="Pairwise evaluation failed">
                  {(pwMutation.error as Error).message}
                </Alert>
              )}
              {pwResult && (
                <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3.5 space-y-2 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Badge variant={pwResult.winner === "tie" ? "neutral" : "success"}>
                      Winner: {String(pwResult.winner)}
                    </Badge>
                    <ResultOriginBadge
                      provider={String(pwResult.evaluation_method ?? "mock")}
                      model={String(pwResult.judge_model ?? "mock-judge")}
                      isMock={Boolean(pwResult.is_mock)}
                    />
                  </div>
                  <p className="text-zinc-700">{String(pwResult.rationale ?? pwResult.error_message ?? "")}</p>
                </div>
              )}
            </CardContent>
          </Card>

          <Card className="min-w-0">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Users className="h-4 w-4 text-zinc-900 shrink-0" />
                Multi-Judge Ensemble &amp; Disagreement Flagging
              </CardTitle>
              <CardDescription>
                Scores Candidate A with multiple judge instances and flags when judge spreads exceed threshold.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <div className="w-44">
                  <label className="mb-1 block text-xs font-medium text-zinc-700">
                    Spread Threshold
                  </label>
                  <Input
                    type="number"
                    min={1}
                    max={4}
                    value={ensThreshold}
                    onChange={(e) => setEnsThreshold(Number(e.target.value) || 2)}
                    className="h-8 text-xs"
                  />
                </div>
                <div className="pt-5">
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={ensMutation.isPending}
                    onClick={() => ensMutation.mutate()}
                  >
                    {ensMutation.isPending ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Users className="h-3.5 w-3.5" />
                    )}
                    Run Ensemble (Candidate A)
                  </Button>
                </div>
              </div>
              {ensMutation.isError && (
                <Alert variant="error" title="Ensemble evaluation failed">
                  {(ensMutation.error as Error).message}
                </Alert>
              )}
              {ensResult && (
                <div className="space-y-3 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge variant={ensResult.has_disagreement ? "warning" : "success"}>
                      {ensResult.has_disagreement ? (
                        <span className="inline-flex items-center gap-1">
                          <AlertTriangle className="h-3 w-3" /> Disagreement Flagged
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1">
                          <CheckCircle2 className="h-3 w-3" /> Judges Agreed
                        </span>
                      )}
                    </Badge>
                    <span className="text-zinc-500">
                      {String(ensResult.successful_judges ?? 0)}/{String(ensResult.judges_count ?? 0)}{" "}
                      judges succeeded
                    </span>
                  </div>
                  {(ensResult.disagreement_reasons as string[] | undefined)?.length ? (
                    <Alert variant="warning">
                      {(ensResult.disagreement_reasons as string[]).join(" · ")}
                    </Alert>
                  ) : null}
                  <div className="grid grid-cols-3 gap-2">
                    <StatCard
                      label="Rel Mean (Spread)"
                      value={`${fmtNullableFloat(ensResult.relevance_mean, 2)} (${String(
                        ensResult.relevance_spread ?? 0
                      )})`}
                    />
                    <StatCard
                      label="Grd Mean (Spread)"
                      value={`${fmtNullableFloat(ensResult.groundedness_mean, 2)} (${String(
                        ensResult.groundedness_spread ?? "N/A"
                      )})`}
                    />
                    <StatCard
                      label="Cmp Mean (Spread)"
                      value={`${fmtNullableFloat(ensResult.completeness_mean, 2)} (${String(
                        ensResult.completeness_spread ?? 0
                      )})`}
                    />
                  </div>
                  <div className="space-y-1.5">
                    {(
                      (ensResult.individual_results as Array<Record<string, unknown>> | undefined) ??
                      []
                    ).map((r, idx) => (
                      <div
                        key={idx}
                        className="flex items-center justify-between rounded-md border border-zinc-200 bg-zinc-50 px-3 py-2 font-mono"
                      >
                        <span className="text-zinc-800">{String(r.judge_model ?? `judge-${idx + 1}`)}</span>
                        <span className="text-zinc-600">
                          {r.status === "ok"
                            ? `R:${String(r.relevance_score)} G:${String(
                                r.groundedness_score ?? "N/A"
                              )} C:${String(r.completeness_score)}`
                            : `ERR: ${String(r.error_category ?? "failed")}`}
                        </span>
                      </div>
                    ))}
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
