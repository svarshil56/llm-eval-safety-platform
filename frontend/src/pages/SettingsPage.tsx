import React, { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { CheckCircle2, KeyRound, Loader2, PlugZap, ShieldCheck } from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatLatency, formatUsd } from "@/lib/utils";
import type { ProviderMode } from "@/types/api";
import {
  PageHeader,
  ResultOriginBadge,
  StatCard,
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

export function SettingsPage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const [probeMode, setProbeMode] = useState<ProviderMode>("mock");
  const [probeRole, setProbeRole] = useState<"main" | "judge">("main");
  const [probeModel, setProbeModel] = useState("");

  const { data: settings, isLoading } = useQuery({
    queryKey: ["settings"],
    queryFn: apiClient.getSettings,
  });

  const { data: catalog } = useQuery({
    queryKey: ["models"],
    queryFn: apiClient.getModels,
  });

  const testMutation = useMutation({
    mutationFn: () =>
      apiClient.testProvider({
        provider_mode: probeMode,
        role: probeRole,
        model_name: probeModel.trim() || undefined,
      }),
  });

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Configuration & Security"
        title="Provider Settings & Connection Check"
        description={
          isBeginner
            ? "Check whether AI models and offline simulation are ready—API keys stay protected safely on your computer."
            : "Sanitized FastAPI settings view, OpenRouter model configuration, and live connectivity probe without secret leakage."
        }
      />

      <Alert variant="info" title="Backend-Only Key Security">
        <code>OPENROUTER_API_KEY</code> and <code>LLM_API_KEY</code> are loaded strictly from{" "}
        <code>.env</code> inside the Python backend. They are never stored in browser{" "}
        <code>localStorage</code>, compiled into Vite bundles, or returned in API JSON.
      </Alert>

      {isLoading ? (
        <Skeleton className="h-44 w-full" />
      ) : settings ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard
            label="Default Runtime Mode"
            value={settings.effective_provider_mode.toUpperCase()}
            hint={
              settings.effective_provider_mode === "mock"
                ? "Zero-cost deterministic mode"
                : "Configured for live API calls"
            }
            tone="brand"
          />
          <StatCard
            label="OpenRouter API Key"
            value={
              settings.openrouter_api_key_configured ? (
                <span className="inline-flex items-center gap-1.5 text-emerald-700 text-lg">
                  <CheckCircle2 className="h-4.5 w-4.5" /> Configured
                </span>
              ) : (
                <span className="text-slate-600 text-lg">Not Set</span>
              )
            }
            icon={<KeyRound className="h-4 w-4" />}
          />
          <StatCard
            label="Main Model"
            value={<span className="font-mono text-sm">{settings.openrouter_model}</span>}
            hint="OPENROUTER_MODEL"
          />
          <StatCard
            label="Independent Judge Model"
            value={<span className="font-mono text-sm">{settings.openrouter_judge_model}</span>}
            hint="OPENROUTER_JUDGE_MODEL"
          />
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <PlugZap className="h-4.5 w-4.5 text-blue-600" />
              Test Provider Connection
            </CardTitle>
            <CardDescription>
              Sends one lightweight prompt to verify connectivity. Failures return real errors without mock fallback.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700">
                  Provider Mode
                </label>
                <Select
                  value={probeMode}
                  onChange={(e) => setProbeMode(e.target.value as ProviderMode)}
                >
                  <option value="mock">Mock (Offline Test)</option>
                  <option value="openrouter">OpenRouter (Live API)</option>
                  <option value="openai_compatible">OpenAI-Compatible</option>
                </Select>
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700">
                  Model Role
                </label>
                <Select
                  value={probeRole}
                  onChange={(e) => setProbeRole(e.target.value as "main" | "judge")}
                >
                  <option value="main">Main Generation Model</option>
                  <option value="judge">Independent Judge Model</option>
                </Select>
              </div>
            </div>

            {probeMode !== "mock" && (
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-700">
                  Custom Model Slug (optional)
                </label>
                <Input
                  value={probeModel}
                  onChange={(e) => setProbeModel(e.target.value)}
                  placeholder="Leave blank to use .env configured model"
                />
              </div>
            )}

            <Button
              variant="primary"
              disabled={testMutation.isPending}
              onClick={() => testMutation.mutate()}
            >
              {testMutation.isPending ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> Probing Provider...
                </>
              ) : (
                <>
                  <PlugZap className="h-4 w-4" /> Test Connection
                </>
              )}
            </Button>

            {testMutation.isError && (
              <Alert variant="error" title="Connection probe failed">
                {(testMutation.error as Error).message}
              </Alert>
            )}

            {testMutation.data && (
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-2.5">
                <ResultOriginBadge
                  provider={testMutation.data.provider}
                  model={testMutation.data.model}
                  isMock={testMutation.data.is_mock}
                />
                <div className="flex flex-wrap gap-4 text-xs text-slate-600">
                  <span>Latency: {formatLatency(testMutation.data.latency_ms)}</span>
                  <span>
                    Tokens: {testMutation.data.total_tokens ?? "N/A"}
                  </span>
                  <span>Cost: {formatUsd(testMutation.data.cost_usd)}</span>
                </div>
                <p className="text-xs text-slate-800 rounded bg-white p-2.5 border border-slate-200">
                  {testMutation.data.response_preview}
                </p>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="lg:col-span-6">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <ShieldCheck className="h-4.5 w-4.5 text-emerald-600" />
              Available Model Catalog &amp; Safe Setup
            </CardTitle>
            <CardDescription>
              Edit <code>.env</code> locally and restart FastAPI to switch default modes or update keys.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {(catalog?.models ?? []).map((m) => (
              <div key={`${m.provider}-${m.id}`} className="rounded-lg border border-slate-200 p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900">{m.label}</span>
                  <Badge variant={m.available ? "success" : "warning"}>
                    {m.available ? "Ready" : "Key Required"}
                  </Badge>
                </div>
                <p className="mt-1 text-slate-500">{m.description}</p>
              </div>
            ))}
            {isAdvanced && settings && (
              <div className="rounded-lg bg-slate-50 p-3 font-mono text-[11px] text-slate-600 space-y-1 border border-slate-200">
                <div>OPENROUTER_BASE_URL={settings.openrouter_base_url}</div>
                <div>TIMEOUT={settings.llm_timeout_seconds}s · RETRIES={settings.openrouter_max_retries}</div>
                <div>DATABASE_PATH={settings.database_path}</div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
