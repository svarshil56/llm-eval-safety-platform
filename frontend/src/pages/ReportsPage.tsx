import React, { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, FileText, Loader2 } from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatTimestamp } from "@/lib/utils";
import { EmptyState, PageHeader } from "@/components/common/StudioComponents";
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
import { Select } from "@/components/ui/input";

export function ReportsPage() {
  const { isBeginner } = useUserMode();
  const queryClient = useQueryClient();
  const [selectedRunId, setSelectedRunId] = useState("");
  const [selectedReportId, setSelectedReportId] = useState<string | null>(null);

  const { data: runsData } = useQuery({
    queryKey: ["runs"],
    queryFn: () => apiClient.listRuns({ kind: "all" }),
  });

  const { data: reportsData, isLoading } = useQuery({
    queryKey: ["reports"],
    queryFn: () => apiClient.listReports(),
  });

  const { data: detailData } = useQuery({
    queryKey: ["report-detail", selectedReportId],
    queryFn: () => apiClient.getReportDetail(selectedReportId!),
    enabled: Boolean(selectedReportId),
  });

  const exportable = runsData?.exportable_options ?? [];
  const reports = reportsData?.reports ?? [];

  useEffect(() => {
    if (exportable.length > 0 && !selectedRunId) {
      setSelectedRunId(exportable[0].run_id);
    }
  }, [exportable, selectedRunId]);

  useEffect(() => {
    if (reports.length > 0 && !selectedReportId) {
      setSelectedReportId(reports[0].report_id);
    }
  }, [reports, selectedReportId]);

  const exportMutation = useMutation({
    mutationFn: () =>
      apiClient.exportReports({
        run_id: selectedRunId,
        formats: ["json", "csv", "markdown"],
        overwrite: true,
      }),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["reports"] });
      if (res.reports.length > 0) {
        setSelectedReportId(res.reports[0].report_id);
      }
    },
  });

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Export & Reporting"
        title="Reports & Export Center"
        description={
          isBeginner
            ? "Generate clean shareable summaries (Markdown, CSV, JSON) for any saved test run—showing only verified results."
            : "Export reproducible JSON, CSV, and Markdown reports backed by persisted evaluation and adversarial safety runs."
        }
      />

      <Card>
        <CardHeader>
          <CardTitle>Generate New Reports</CardTitle>
          <CardDescription>
            Creates JSON, CSV, and Markdown exports directly from persisted SQLite runs.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
            <Select
              value={selectedRunId}
              onChange={(e) => setSelectedRunId(e.target.value)}
              className="flex-1 min-w-0"
              disabled={exportable.length === 0}
            >
              {exportable.length === 0 ? (
                <option value="">No persisted runs available</option>
              ) : (
                exportable.map((opt) => (
                  <option key={opt.run_id} value={opt.run_id}>
                    {opt.label}
                  </option>
                ))
              )}
            </Select>
            <Button
              variant="primary"
              disabled={!selectedRunId || exportMutation.isPending}
              onClick={() => exportMutation.mutate()}
            >
              {exportMutation.isPending ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> Exporting...
                </>
              ) : (
                <>
                  <FileText className="h-4 w-4" /> Export JSON + CSV + Markdown
                </>
              )}
            </Button>
          </div>
          {exportMutation.isError && (
            <Alert variant="error" title="Report export failed">
              {(exportMutation.error as Error).message}
            </Alert>
          )}
        </CardContent>
      </Card>

      {isLoading ? (
        <Skeleton className="h-64 w-full" />
      ) : reports.length === 0 ? (
        <EmptyState
          icon={<FileText className="h-5 w-5" />}
          title="No reports exported yet"
          description="Select any completed evaluation or safety run above and click Export to generate downloadable files."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-5 min-w-0">
            <CardHeader>
              <CardTitle>Saved Reports</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 max-h-[460px] overflow-auto">
              {reports.map((rep) => (
                <div
                  key={rep.report_id}
                  onClick={() => setSelectedReportId(rep.report_id)}
                  className={`cursor-pointer rounded-lg border p-3 text-xs transition-colors ${
                    selectedReportId === rep.report_id
                      ? "border-zinc-900 bg-zinc-50"
                      : "border-zinc-200 hover:bg-zinc-50/70"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-zinc-900 truncate">
                      {rep.run_id}
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {rep.file_exists === false && (
                        <Badge variant="warning">Missing</Badge>
                      )}
                      <Badge variant="neutral">{rep.format.toUpperCase()}</Badge>
                    </div>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[11px] text-zinc-500">
                    <span>{rep.report_type}</span>
                    <span>{formatTimestamp(rep.created_at)}</span>
                  </div>
                </div>
              ))}
            </CardContent>
          </Card>

          <Card className="lg:col-span-7 min-w-0">
            <CardHeader className="flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0">
                <CardTitle>Report Preview</CardTitle>
                <CardDescription className="truncate">
                  {detailData?.report.report_id ?? "Select a report from the list"}
                </CardDescription>
              </div>
              {selectedReportId && detailData?.content && !detailData?.read_error ? (
                <a href={apiClient.getReportDownloadUrl(selectedReportId)} download className="shrink-0">
                  <Button variant="outline" size="sm" className="gap-1.5">
                    <Download className="h-4 w-4" /> Download
                  </Button>
                </a>
              ) : selectedReportId && detailData?.read_error ? (
                <Button
                  variant="outline"
                  size="sm"
                  className="gap-1.5 shrink-0"
                  disabled={exportMutation.isPending}
                  onClick={() => {
                    if (detailData?.report.run_id) {
                      setSelectedRunId(detailData.report.run_id);
                      apiClient
                        .exportReports({
                          run_id: detailData.report.run_id,
                          formats: ["json", "csv", "markdown"],
                          overwrite: true,
                        })
                        .then((res) => {
                          queryClient.invalidateQueries({ queryKey: ["reports"] });
                          if (res.reports.length > 0) {
                            setSelectedReportId(res.reports[0].report_id);
                          }
                        });
                    }
                  }}
                >
                  <FileText className="h-4 w-4" /> Re-export Run Reports
                </Button>
              ) : null}
            </CardHeader>
            <CardContent className="space-y-3">
              {detailData?.read_error ? (
                <Alert variant="warning" title="Report file missing on disk">
                  {detailData.read_error}
                </Alert>
              ) : (
                <pre className="max-h-[430px] overflow-auto rounded-lg border border-zinc-200 bg-zinc-50 p-4 font-mono text-xs text-zinc-800 whitespace-pre-wrap">
                  {detailData?.content ?? "Loading report content..."}
                </pre>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
