import React, { useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { GitCompare, Loader2, ShieldCheck, TriangleAlert } from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatLatency, formatPercent } from "@/lib/utils";
import {
  EmptyState,
  PageHeader,
  StatCard,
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
  const { data: runsData, isLoading } = useQuery({
    queryKey: ["runs"],
    queryFn: () => apiClient.listRuns({ kind: "all" }),
  });

  const options = runsData?.exportable_options ?? [];
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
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

  const compareMutation = useMutation({
    mutationFn: () =>
      apiClient.compareRuns({
        baseline_run_id: baselineId,
        candidate_run_id: candidateId,
        include_regression_gate: true,
      }),
    onSuccess: (resp) => setResult(resp),
  });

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
        eyebrow="Model & Run Comparison"
        title="Compare Runs & Trade-Offs"
        description={
          isBeginner
            ? "Compare two saved runs side-by-side to understand accuracy, speed, and safety trade-offs without cherry-picking."
            : "Paired test-case comparison, dataset compatibility checks, benchmark deltas, and PASS/FAIL/REVIEW regression gates."
        }
      />

      {!isLoading && options.length < 2 ? (
        <EmptyState
          icon={<GitCompare className="h-5 w-5" />}
          title="Need at least two persisted runs to compare"
          description="Execute at least two evaluation runs or two safety suites first, then return here to inspect deltas."
        />
      ) : (
        <Card>
          <CardHeader>
            <CardTitle>Select Baseline &amp; Candidate</CardTitle>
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
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-semibold text-slate-900">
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
                hint={`${String(baselineSum.total_examples ?? 0)} cases`}
              />
              <StatCard
                label="Candidate Pass Rate"
                value={formatPercent(candidateSum.pass_rate as number | null)}
                hint={`Delta: ${
                  deltaSum?.pass_rate_delta !== null && deltaSum?.pass_rate_delta !== undefined
                    ? `${(Number(deltaSum.pass_rate_delta) * 100).toFixed(1)}%`
                    : "N/A"
                }`}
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
    </div>
  );
}
