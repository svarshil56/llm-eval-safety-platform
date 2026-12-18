import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Database, FileSpreadsheet, Upload, XCircle } from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatBytes } from "@/lib/utils";
import { PageHeader, StatCard } from "@/components/common/StudioComponents";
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

export function DatasetsPage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const queryClient = useQueryClient();
  const [selectedName, setSelectedName] = useState<string>("phase5_eval.jsonl");
  const [uploadKind, setUploadKind] = useState<"eval" | "safety">("eval");
  const [uploadFile, setUploadFile] = useState<File | null>(null);

  const { data: listData, isLoading: listLoading } = useQuery({
    queryKey: ["datasets"],
    queryFn: apiClient.listDatasets,
  });

  const { data: previewData, isLoading: previewLoading } = useQuery({
    queryKey: ["dataset-preview", selectedName],
    queryFn: () => apiClient.previewDataset(selectedName, 50),
    enabled: Boolean(selectedName),
  });

  const uploadMutation = useMutation({
    mutationFn: () => {
      if (!uploadFile) throw new Error("Choose a .jsonl or .csv file first.");
      return apiClient.uploadDataset(uploadFile, uploadKind, true);
    },
    onSuccess: (res) => {
      setSelectedName(res.summary.name);
      setUploadFile(null);
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
      queryClient.invalidateQueries({ queryKey: ["dataset-preview", res.summary.name] });
    },
  });

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Datasets"
        title="Datasets & Schema Validation"
        description={
          isBeginner
            ? "Browse built-in test suites or upload your own JSONL/CSV files. Invalid records and duplicate IDs are caught automatically."
            : "Manage JSONL/CSV evaluation and synthetic safety datasets with Pydantic validation and deterministic content hashing."
        }
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Upload & List */}
        <div className="lg:col-span-5 space-y-5">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm">
                <Upload className="h-4 w-4 text-blue-600" />
                Upload JSONL / CSV Dataset
              </CardTitle>
              <CardDescription>
                Files are validated against strict schemas before saving to <code>data/datasets/</code>.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <Select
                  value={uploadKind}
                  onChange={(e) => setUploadKind(e.target.value as "eval" | "safety")}
                >
                  <option value="eval">Evaluation Dataset</option>
                  <option value="safety">Safety Adversarial (JSONL)</option>
                </Select>
                <input
                  type="file"
                  accept=".jsonl,.csv"
                  onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                  className="text-xs text-slate-600 file:mr-2 file:rounded-md file:border file:border-slate-200 file:bg-slate-50 file:px-2.5 file:py-1 file:text-xs file:font-medium hover:file:bg-slate-100"
                />
              </div>

              {uploadMutation.isError && (
                <Alert variant="error" title="Upload rejected">
                  {(uploadMutation.error as Error).message}
                </Alert>
              )}
              {uploadMutation.isSuccess && (
                <Alert variant="success">
                  Validated and saved <strong>{uploadMutation.data.summary.name}</strong> (
                  {uploadMutation.data.summary.record_count} records).
                </Alert>
              )}

              <Button
                variant="primary"
                size="sm"
                disabled={!uploadFile || uploadMutation.isPending}
                onClick={() => uploadMutation.mutate()}
              >
                Validate &amp; Save Dataset
              </Button>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm">
                <Database className="h-4 w-4 text-slate-600" />
                Available Datasets
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              {listLoading ? (
                <div className="space-y-2">
                  <Skeleton className="h-12 w-full" />
                  <Skeleton className="h-12 w-full" />
                </div>
              ) : (
                (listData?.datasets ?? []).map((ds) => (
                  <button
                    key={ds.name}
                    type="button"
                    onClick={() => setSelectedName(ds.name)}
                    className={`w-full rounded-lg border p-3 text-left transition-all ${
                      selectedName === ds.name
                        ? "border-blue-600 bg-blue-50/50"
                        : "border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-slate-900 truncate">
                        {ds.name}
                      </span>
                      <Badge variant={ds.valid ? "success" : "danger"}>
                        {ds.valid ? ds.kind : "invalid"}
                      </Badge>
                    </div>
                    <div className="mt-1 flex items-center gap-3 text-[11px] text-slate-500">
                      <span>{ds.record_count ?? "?"} rows</span>
                      <span>{ds.format.toUpperCase()}</span>
                      <span>{formatBytes(ds.size_bytes)}</span>
                    </div>
                  </button>
                ))
              )}
            </CardContent>
          </Card>
        </div>

        {/* Preview Panel */}
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FileSpreadsheet className="h-4.5 w-4.5 text-blue-600" />
              Dataset Inspector · {selectedName}
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            {previewLoading ? (
              <Skeleton className="h-64 w-full" />
            ) : previewData ? (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                  <StatCard
                    label="Validation Status"
                    value={
                      previewData.summary.valid ? (
                        <span className="inline-flex items-center gap-1.5 text-emerald-700 text-base">
                          <CheckCircle2 className="h-4 w-4" /> Valid Schema
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-rose-700 text-base">
                          <XCircle className="h-4 w-4" /> Invalid
                        </span>
                      )
                    }
                  />
                  <StatCard
                    label="Record Count"
                    value={previewData.summary.record_count ?? 0}
                  />
                  {isAdvanced && (
                    <StatCard
                      label="Version Hash"
                      value={
                        <span className="font-mono text-sm">
                          {previewData.summary.version ?? "N/A"}
                        </span>
                      }
                    />
                  )}
                </div>

                {Object.keys(previewData.summary.categories).length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {Object.entries(previewData.summary.categories).map(([k, count]) => (
                      <Badge key={k} variant="neutral">
                        {k}: {count}
                      </Badge>
                    ))}
                  </div>
                )}

                <div className="max-h-[420px] overflow-auto rounded-lg border border-slate-200 divide-y divide-slate-100">
                  {previewData.records.slice(0, 20).map((rec, idx) => (
                    <div key={idx} className="p-3 text-xs space-y-1">
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-slate-800">
                          {String(rec.id ?? rec.test_id ?? rec.sample_id ?? `row-${idx + 1}`)}
                        </span>
                        {Boolean(rec.category) && (
                          <Badge variant="info">{String(rec.category)}</Badge>
                        )}
                      </div>
                      <p className="text-slate-700">
                        {String(rec.input ?? rec.user_input ?? rec.question ?? "")}
                      </p>
                      {isAdvanced && (
                        <pre className="mt-1 rounded bg-slate-50 p-2 font-mono text-[11px] text-slate-600 overflow-x-auto">
                          {JSON.stringify(rec, null, 2)}
                        </pre>
                      )}
                    </div>
                  ))}
                </div>
              </>
            ) : null}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
