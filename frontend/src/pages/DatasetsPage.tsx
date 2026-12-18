import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Database, FileSpreadsheet, Trash2, Upload, XCircle } from "lucide-react";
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

  const deleteMutation = useMutation({
    mutationFn: (name: string) => apiClient.deleteDataset(name),
    onSuccess: () => {
      setSelectedName("phase5_eval.jsonl");
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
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
        <div className="lg:col-span-5 min-w-0 space-y-5">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm">
                <Upload className="h-4 w-4 text-zinc-800 shrink-0" />
                Upload JSONL / CSV Dataset
              </CardTitle>
              <CardDescription>
                Files are validated against strict schemas before saving to <code>data/datasets/</code>.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-zinc-700">
                  Dataset Kind
                </label>
                <Select
                  value={uploadKind}
                  onChange={(e) => setUploadKind(e.target.value as "eval" | "safety")}
                >
                  <option value="eval">Evaluation Dataset (.jsonl / .csv)</option>
                  <option value="safety">Safety Adversarial (.jsonl)</option>
                </Select>
              </div>

              <label className="block w-full cursor-pointer rounded-lg border border-dashed border-zinc-300 bg-zinc-50/70 px-3 py-3 text-center hover:border-zinc-400 transition-colors">
                <input
                  type="file"
                  accept=".jsonl,.csv"
                  onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                  className="sr-only"
                />
                <span className="text-xs font-medium text-zinc-700">
                  {uploadFile ? uploadFile.name : "Click to select a .jsonl or .csv file"}
                </span>
              </label>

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
                className="w-full"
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
                <Database className="h-4 w-4 text-zinc-600 shrink-0" />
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
                        ? "border-zinc-900 bg-zinc-50"
                        : "border-zinc-200 hover:bg-zinc-50/70"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-zinc-900 truncate">
                        {ds.name}
                      </span>
                      <Badge variant={ds.valid ? "success" : "danger"}>
                        {ds.valid ? ds.kind : "invalid"}
                      </Badge>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-3 text-[11px] text-zinc-500">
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

        <Card className="lg:col-span-7 min-w-0">
          <CardHeader className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2 min-w-0">
              <FileSpreadsheet className="h-4 w-4 text-zinc-800 shrink-0" />
              <span className="truncate">Dataset Inspector · {selectedName}</span>
            </CardTitle>
            <Button
              variant="outline"
              size="sm"
              disabled={deleteMutation.isPending}
              onClick={() => deleteMutation.mutate(selectedName)}
              title="Delete uploaded dataset (core datasets remain protected)"
            >
              <Trash2 className="h-3.5 w-3.5 text-rose-600" /> Delete
            </Button>
          </CardHeader>
          <CardContent className="space-y-4">
            {deleteMutation.isError && (
              <Alert variant="warning">{(deleteMutation.error as Error).message}</Alert>
            )}
            {previewLoading ? (
              <Skeleton className="h-64 w-full" />
            ) : previewData ? (
              <>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <StatCard
                    label="Validation Status"
                    value={
                      previewData.summary.valid ? (
                        <span className="inline-flex items-center gap-1.5 text-emerald-700 text-base">
                          <CheckCircle2 className="h-4 w-4 shrink-0" /> Valid Schema
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-rose-700 text-base">
                          <XCircle className="h-4 w-4 shrink-0" /> Invalid
                        </span>
                      )
                    }
                  />
                  <StatCard label="Record Count" value={previewData.summary.record_count ?? 0} />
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

                {previewData.summary.validation_error && (
                  <Alert variant="error" title="Dataset Validation Failed">
                    {previewData.summary.validation_error}
                  </Alert>
                )}

                {Object.keys(previewData.summary.categories).length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {Object.entries(previewData.summary.categories).map(([k, count]) => (
                      <Badge key={k} variant="neutral">
                        {k}: {count}
                      </Badge>
                    ))}
                  </div>
                )}

                <div className="max-h-[420px] overflow-auto rounded-lg border border-zinc-200 divide-y divide-zinc-100">
                  {previewData.records.slice(0, 20).map((rec, idx) => (
                    <div key={idx} className="p-3 text-xs space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono font-semibold text-zinc-900">
                          {String(rec.id ?? rec.test_id ?? rec.sample_id ?? `row-${idx + 1}`)}
                        </span>
                        {Boolean(rec.category) && (
                          <Badge variant="neutral">{String(rec.category)}</Badge>
                        )}
                      </div>
                      <p className="text-zinc-700">
                        {String(rec.input ?? rec.user_input ?? rec.question ?? "")}
                      </p>
                      {isAdvanced && (
                        <pre className="mt-1 rounded bg-zinc-50 p-2 font-mono text-[11px] text-zinc-600 overflow-x-auto">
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
