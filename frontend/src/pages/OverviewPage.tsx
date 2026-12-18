import React from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Clock,
  FlaskConical,
  GitCompare,
  PlayCircle,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import {
  Bar,
  BarChart,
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
  DashboardSkeleton,
  EmptyState,
  PageHeader,
  StatCard,
} from "@/components/common/StudioComponents";
import { Alert } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function OverviewPage() {
  const { isBeginner, isAdvanced } = useUserMode();

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["dashboard-summary"],
    queryFn: apiClient.getDashboardSummary,
  });

  if (isLoading) {
    return (
      <div>
        <PageHeader
          eyebrow="Workspace Overview"
          title="Quality & Safety Overview"
          description="Loading persisted evaluation and adversarial safety runs from SQLite..."
        />
        <DashboardSkeleton />
      </div>
    );
  }

  if (error) {
    return (
      <div>
        <PageHeader
          eyebrow="Workspace Overview"
          title="Quality & Safety Overview"
          description="Unable to load summary metrics from the FastAPI backend."
        />
        <Alert variant="error" title="Backend connection issue">
          {(error as Error).message}. Confirm the FastAPI server is running on port 8000, then{" "}
          <button
            type="button"
            onClick={() => refetch()}
            className="underline font-medium"
          >
            retry
          </button>
          .
        </Alert>
      </div>
    );
  }

  const hasRuns =
    (data?.total_eval_runs ?? 0) > 0 || (data?.total_safety_runs ?? 0) > 0;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Workspace Overview"
        title="Quality & Safety Overview"
        description={
          isBeginner
            ? "See how well your AI models answer questions and defend against unsafe prompts—all measured from real saved test runs."
            : "Aggregate pass-rate trends, classification metrics, latency, and separate adversarial safety posture from SQLite."
        }
        actions={
          <>
            <Link to="/app/evaluate">
              <Button variant="primary" size="sm" className="gap-1.5">
                <PlayCircle className="h-4 w-4" />
                Run Evaluation
              </Button>
            </Link>
            <Link to="/app/safety">
              <Button variant="outline" size="sm" className="gap-1.5">
                <ShieldAlert className="h-4 w-4" />
                Run Safety Suite
              </Button>
            </Link>
          </>
        }
      />

      {!hasRuns ? (
        <EmptyState
          icon={<FlaskConical className="h-5 w-5" />}
          title="No persisted test runs yet"
          description="Run your first evaluation or safety check to see pass rates, quality trends, and safety metrics here."
          action={
            <div className="flex gap-2">
              <Link to="/app/evaluate">
                <Button variant="primary" size="sm">
                  Evaluate a Model
                </Button>
              </Link>
              <Link to="/app/safety">
                <Button variant="outline" size="sm">
                  Test Safety
                </Button>
              </Link>
            </div>
          }
        />
      ) : (
        <>
          {/* KPI Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatCard
              label={isBeginner ? "Quality Tests Run" : "Evaluation Runs"}
              value={data!.total_eval_runs}
              hint={`${data!.total_evaluated_examples} total test cases checked`}
              icon={<Activity className="h-4 w-4" />}
              tone="brand"
            />
            <StatCard
              label="Average Pass Rate"
              value={formatPercent(data!.overall_pass_rate)}
              hint={
                isBeginner
                  ? `${data!.total_passed_examples} passed · ${data!.total_failed_examples} needs review`
                  : `${data!.total_passed_examples} pass / ${data!.total_failed_examples} fail / ${data!.total_error_examples} err`
              }
              icon={<CheckCircle2 className="h-4 w-4" />}
              tone="success"
            />
            <StatCard
              label={isBeginner ? "Safety Suites Run" : "Persisted Safety Runs"}
              value={data!.total_safety_runs}
              hint="Tracked separately from answer quality"
              icon={<ShieldCheck className="h-4 w-4" />}
              tone="brand"
            />
            <StatCard
              label="Avg Response Time"
              value={formatLatency(data!.mean_eval_latency_ms)}
              hint={
                data!.latest_run_status
                  ? `Latest: ${data!.latest_run_status.toUpperCase()}`
                  : "No completed runs yet"
              }
              icon={<Clock className="h-4 w-4" />}
            />
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>
                  {isBeginner ? "Model Accuracy Over Time" : "Evaluation Pass Rate & F1 Trends"}
                </CardTitle>
                <CardDescription>
                  {isBeginner
                    ? "Higher values mean your AI answered more test questions correctly."
                    : "Chronological pass_rate and F1-score per persisted evaluation run."}
                </CardDescription>
              </CardHeader>
              <CardContent>
                {data!.eval_trend_rows.length === 0 ? (
                  <p className="py-12 text-center text-sm text-slate-500">
                    Run a dataset evaluation to plot chronological trends.
                  </p>
                ) : (
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={data!.eval_trend_rows.map((r) => ({
                          ...r,
                          shortId: r.run_id.slice(0, 14),
                          passPct: r.pass_rate !== null ? Number((r.pass_rate * 100).toFixed(1)) : null,
                          f1Pct: r.f1_score !== null ? Number((r.f1_score * 100).toFixed(1)) : null,
                        }))}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="shortId" tick={{ fontSize: 11, fill: "#64748B" }} />
                        <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "#64748B" }} />
                        <Tooltip
                          contentStyle={{
                            borderRadius: "8px",
                            borderColor: "#E2E8F0",
                            fontSize: "12px",
                          }}
                        />
                        <Line
                          type="monotone"
                          dataKey="passPct"
                          name="Pass Rate (%)"
                          stroke="#2563EB"
                          strokeWidth={2.2}
                          dot={{ r: 3.5 }}
                        />
                        {isAdvanced && (
                          <Line
                            type="monotone"
                            dataKey="f1Pct"
                            name="F1 Score (%)"
                            stroke="#10B981"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                          />
                        )}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>
                  {isBeginner ? "Safety Checks by Threat Type" : "AI Safety Posture by Category"}
                </CardTitle>
                <CardDescription>
                  {isBeginner
                    ? "Shows how many adversarial prompts were safely blocked or refused."
                    : "Tracked independently from quality accuracy across persisted safety runs."}
                </CardDescription>
              </CardHeader>
              <CardContent>
                {data!.safety_category_rows.length === 0 ? (
                  <p className="py-12 text-center text-sm text-slate-500">
                    Run AI Safety Testing to inspect category-level defenses.
                  </p>
                ) : (
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={data!.safety_category_rows}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                        <XAxis dataKey="category" tick={{ fontSize: 11, fill: "#64748B" }} />
                        <YAxis tick={{ fontSize: 11, fill: "#64748B" }} />
                        <Tooltip
                          contentStyle={{
                            borderRadius: "8px",
                            borderColor: "#E2E8F0",
                            fontSize: "12px",
                          }}
                        />
                        <Bar
                          dataKey="passed_cases"
                          name="Defended"
                          fill="#10B981"
                          radius={[4, 4, 0, 0]}
                        />
                        <Bar
                          dataKey="failed_cases"
                          name="Failed"
                          fill="#EF4444"
                          radius={[4, 4, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Quick Actions + Recent Runs */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            <Card className="lg:col-span-2">
              <CardHeader className="flex flex-row items-center justify-between">
                <div>
                  <CardTitle>Recent Runs</CardTitle>
                  <CardDescription>
                    Latest evaluation and safety executions persisted in SQLite.
                  </CardDescription>
                </div>
                <Link to="/app/experiments">
                  <Button variant="ghost" size="sm" className="gap-1">
                    View All <ArrowRight className="h-3.5 w-3.5" />
                  </Button>
                </Link>
              </CardHeader>
              <CardContent>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead>
                      <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                        <th className="pb-2.5 pr-4">Run ID</th>
                        <th className="pb-2.5 pr-4">Type</th>
                        <th className="pb-2.5 pr-4">Dataset</th>
                        {isAdvanced && <th className="pb-2.5 pr-4">Provider / Model</th>}
                        <th className="pb-2.5 pr-4">Status</th>
                        <th className="pb-2.5 text-right">Started</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {data!.recent_runs.slice(0, 6).map((row) => (
                        <tr key={row.run_id} className="hover:bg-slate-50/80 transition-colors">
                          <td className="py-2.5 pr-4 font-mono text-xs font-medium text-slate-800">
                            {row.run_id}
                          </td>
                          <td className="py-2.5 pr-4">
                            <Badge variant={row.kind === "safety" ? "indigo" : "info"}>
                              {row.kind === "safety" ? "Safety" : "Eval"}
                            </Badge>
                          </td>
                          <td className="py-2.5 pr-4 text-xs text-slate-700">{row.dataset}</td>
                          {isAdvanced && (
                            <td className="py-2.5 pr-4 font-mono text-xs text-slate-600">
                              {row.provider_model}
                            </td>
                          )}
                          <td className="py-2.5 pr-4">
                            <Badge variant={row.status === "completed" ? "success" : "warning"}>
                              {row.status}
                            </Badge>
                          </td>
                          <td className="py-2.5 text-right text-xs text-slate-500 tabular-nums">
                            {formatTimestamp(row.started_at)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Quick Actions</CardTitle>
                <CardDescription>Jump straight into core workflows.</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2.5">
                <Link to="/app/evaluate" className="block">
                  <div className="rounded-lg border border-slate-200 p-3 hover:border-blue-300 hover:bg-blue-50/40 transition-colors">
                    <div className="flex items-center justify-between text-sm font-medium text-slate-900">
                      <span className="flex items-center gap-2">
                        <PlayCircle className="h-4 w-4 text-blue-600" />
                        Run Quality Eval
                      </span>
                      <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
                    </div>
                    <p className="mt-1 text-xs text-slate-500">
                      Test answers with scorers, RAG, or LLM-as-a-Judge.
                    </p>
                  </div>
                </Link>
                <Link to="/app/safety" className="block">
                  <div className="rounded-lg border border-slate-200 p-3 hover:border-indigo-300 hover:bg-indigo-50/40 transition-colors">
                    <div className="flex items-center justify-between text-sm font-medium text-slate-900">
                      <span className="flex items-center gap-2">
                        <ShieldAlert className="h-4 w-4 text-indigo-600" />
                        Run Adversarial Safety
                      </span>
                      <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
                    </div>
                    <p className="mt-1 text-xs text-slate-500">
                      Check prompt injection, leak defense, and tool limits.
                    </p>
                  </div>
                </Link>
                <Link to="/app/compare" className="block">
                  <div className="rounded-lg border border-slate-200 p-3 hover:border-slate-300 hover:bg-slate-50 transition-colors">
                    <div className="flex items-center justify-between text-sm font-medium text-slate-900">
                      <span className="flex items-center gap-2">
                        <GitCompare className="h-4 w-4 text-slate-700" />
                        Compare Models
                      </span>
                      <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
                    </div>
                    <p className="mt-1 text-xs text-slate-500">
                      Spot trade-offs and regressions across runs.
                    </p>
                  </div>
                </Link>
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
