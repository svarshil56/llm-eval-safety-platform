import React, { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  PlugZap,
  ShieldCheck,
  Unplug,
} from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatLatency, formatTimestamp, formatUsd } from "@/lib/utils";
import type { ProviderMode } from "@/types/api";
import { ModelSelector } from "@/components/common/ModelSelector";
import {
  PageHeader,
  ResultOriginBadge,
  StatCard,
} from "@/components/common/StudioComponents";
import { Alert } from "@/components/ui/feedback";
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
  const queryClient = useQueryClient();

  const [providerChoice, setProviderChoice] = useState<"openrouter" | "openai_compatible">(
    "openrouter"
  );
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [verifyOnConnect, setVerifyOnConnect] = useState(true);

  const [genModel, setGenModel] = useState("mock-default");
  const [judgeModel, setJudgeModel] = useState("mock-default");
  const [probeMode, setProbeMode] = useState<ProviderMode>("mock");
  const [probeRole, setProbeRole] = useState<"main" | "judge">("main");

  const { data: statusData } = useQuery({
    queryKey: ["provider-status"],
    queryFn: apiClient.getProviderStatus,
  });

  const { data: settings } = useQuery({
    queryKey: ["settings"],
    queryFn: apiClient.getSettings,
  });

  const {
    data: catalog,
    isFetching: catalogFetching,
    refetch: refetchCatalog,
  } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiClient.getModels(false),
  });

  useEffect(() => {
    if (statusData) {
      if (statusData.generation_model) setGenModel(statusData.generation_model);
      if (statusData.judge_model) setJudgeModel(statusData.judge_model);
      if (statusData.connected && statusData.provider) {
        setProbeMode(statusData.provider);
      }
    }
  }, [statusData]);

  const invalidateSessionQueries = () => {
    queryClient.invalidateQueries({ queryKey: ["provider-status"] });
    queryClient.invalidateQueries({ queryKey: ["health"] });
    queryClient.invalidateQueries({ queryKey: ["settings"] });
    queryClient.invalidateQueries({ queryKey: ["models"] });
  };

  const connectMutation = useMutation({
    mutationFn: () =>
      apiClient.connectProvider({
        provider: providerChoice,
        api_key: apiKeyInput,
        generation_model: genModel !== "mock-default" ? genModel : undefined,
        judge_model: judgeModel !== "mock-default" ? judgeModel : undefined,
        verify_connection: verifyOnConnect,
      }),
    onSuccess: () => {
      setApiKeyInput("");
      setShowKey(false);
      invalidateSessionQueries();
    },
  });

  const disconnectMutation = useMutation({
    mutationFn: apiClient.disconnectProvider,
    onSuccess: () => {
      setApiKeyInput("");
      setProbeMode("mock");
      setGenModel("mock-default");
      setJudgeModel("mock-default");
      invalidateSessionQueries();
    },
  });

  const saveModelsMutation = useMutation({
    mutationFn: () =>
      apiClient.updateSelectedModels({
        generation_model: genModel,
        judge_model: judgeModel,
      }),
    onSuccess: invalidateSessionQueries,
  });

  const testMutation = useMutation({
    mutationFn: () =>
      apiClient.testProvider({
        provider_mode: probeMode,
        role: probeRole,
        model_name:
          probeMode === "mock"
            ? undefined
            : probeRole === "judge"
            ? judgeModel
            : genModel,
        api_key_override: apiKeyInput.trim() || undefined,
      }),
  });

  const models = catalog?.models ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Provider Configuration & Security"
        title="Settings & Dynamic API Keys"
        description={
          isBeginner
            ? "Connect your own OpenRouter API key securely right here in the website—no .env editing required. Your key stays isolated in a temporary server session."
            : "Configure per-session OpenRouter credentials, inspect dynamic model capabilities/pricing, and bind independent generation & judge models."
        }
      />

      <Alert variant="info" title="Ephemeral Server-Side Session Storage">
        API keys submitted here are stored only inside an isolated, time-limited in-memory session
        on the Python backend. Keys are <strong>never</strong> returned in API responses, stored in{" "}
        <code>localStorage</code>/<code>sessionStorage</code>, written to SQLite, or logged.
      </Alert>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          label="Connection Status"
          value={
            statusData?.connected ? (
              <span className="inline-flex items-center gap-1.5 text-emerald-700 text-lg">
                <CheckCircle2 className="h-4 w-4 shrink-0" /> Connected
              </span>
            ) : (
              <span className="text-zinc-600 text-lg">Not Connected</span>
            )
          }
          hint={
            statusData?.credential_source === "session"
              ? `Session key (${statusData.masked_key})`
              : statusData?.credential_source === "env_fallback"
              ? `Developer .env fallback (${statusData.masked_key})`
              : "Offline Mock mode ready"
          }
          icon={<KeyRound className="h-4 w-4" />}
        />
        <StatCard
          label="Active Generation Model"
          value={<span className="font-mono text-xs break-all">{genModel}</span>}
          hint="Used for answers, RAG, playground & evals"
          tone="brand"
        />
        <StatCard
          label="Independent Judge Model"
          value={<span className="font-mono text-xs break-all">{judgeModel}</span>}
          hint="Separate rubric scoring model"
        />
        <StatCard
          label="OpenRouter Catalog"
          value={models.length > 1 ? `${models.length - 1} models` : "Fallback"}
          hint={
            catalog?.catalog_source === "openrouter_live"
              ? "Synced from openrouter.ai/api/v1/models"
              : "Using configured model defaults"
          }
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-6 min-w-0">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <KeyRound className="h-4 w-4 text-zinc-800 shrink-0" />
              Connect LLM Provider
            </CardTitle>
            <CardDescription>
              Enter your API key below. Once connected, only a masked suffix is shown.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                Provider
              </label>
              <Select
                value={providerChoice}
                onChange={(e) =>
                  setProviderChoice(e.target.value as "openrouter" | "openai_compatible")
                }
              >
                <option value="openrouter">OpenRouter (Recommended · openrouter.ai/api/v1)</option>
                <option value="openai_compatible">OpenAI-Compatible Endpoint</option>
              </Select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-700">
                API Key
              </label>
              <div className="flex gap-2">
                <Input
                  type={showKey ? "text" : "password"}
                  value={apiKeyInput}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                  placeholder="sk-or-v1-..."
                  autoComplete="off"
                />
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => setShowKey((s) => !s)}
                  aria-label={showKey ? "Hide API key" : "Show API key"}
                >
                  {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </Button>
              </div>
            </div>

            <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
              <input
                type="checkbox"
                checked={verifyOnConnect}
                onChange={(e) => setVerifyOnConnect(e.target.checked)}
                className="rounded border-zinc-300 text-zinc-900"
              />
              Verify API key against OpenRouter before activating session
            </label>

            {connectMutation.isError && (
              <Alert variant="error" title="Connection failed">
                {(connectMutation.error as Error).message}
              </Alert>
            )}
            {statusData?.connected && (
              <Alert variant="success">
                Connected as <strong>{statusData.masked_key}</strong> ({statusData.credential_source}
                {statusData.expires_at
                  ? ` · expires ${formatTimestamp(statusData.expires_at)}`
                  : ""}
                ).
              </Alert>
            )}

            <div className="flex flex-wrap gap-2.5">
              <Button
                variant="primary"
                disabled={!apiKeyInput.trim() || connectMutation.isPending}
                onClick={() => connectMutation.mutate()}
              >
                {connectMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Connecting...
                  </>
                ) : (
                  <>
                    <ShieldCheck className="h-4 w-4" /> Connect Provider
                  </>
                )}
              </Button>
              <Button
                variant="outline"
                disabled={!statusData?.connected || disconnectMutation.isPending}
                onClick={() => disconnectMutation.mutate()}
              >
                <Unplug className="h-4 w-4" /> Disconnect
              </Button>
            </div>

            <hr className="border-zinc-200" />

            <div className="space-y-3">
              <div className="text-xs font-semibold text-zinc-800">Test Connectivity Probe</div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <Select
                  value={probeMode}
                  onChange={(e) => setProbeMode(e.target.value as ProviderMode)}
                >
                  <option value="mock">Mock (Offline Free)</option>
                  <option value="openrouter">OpenRouter</option>
                  <option value="openai_compatible">OpenAI-Compatible</option>
                </Select>
                <Select
                  value={probeRole}
                  onChange={(e) => setProbeRole(e.target.value as "main" | "judge")}
                >
                  <option value="main">Test Generation Model</option>
                  <option value="judge">Test Judge Model</option>
                </Select>
              </div>
              <Button
                variant="outline"
                size="sm"
                disabled={testMutation.isPending}
                onClick={() => testMutation.mutate()}
              >
                {testMutation.isPending ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <PlugZap className="h-3.5 w-3.5" />
                )}
                Test Connection
              </Button>

              {testMutation.isError && (
                <Alert variant="error" title="Probe failed">
                  {(testMutation.error as Error).message}
                </Alert>
              )}
              {testMutation.data && (
                <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3 space-y-2 text-xs">
                  <ResultOriginBadge
                    provider={testMutation.data.provider}
                    model={testMutation.data.model}
                    isMock={testMutation.data.is_mock}
                  />
                  <div className="flex flex-wrap gap-4 text-zinc-600">
                    <span>Latency: {formatLatency(testMutation.data.latency_ms)}</span>
                    <span>Tokens: {testMutation.data.total_tokens ?? "N/A"}</span>
                    <span>Cost: {formatUsd(testMutation.data.cost_usd)}</span>
                  </div>
                  <p className="rounded bg-white p-2 border border-zinc-200 text-zinc-800">
                    {testMutation.data.response_preview}
                  </p>
                </div>
              )}
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-6 min-w-0">
          <CardHeader>
            <CardTitle>Searchable Model Selection</CardTitle>
            <CardDescription>
              Pick independent Generation and Judge models dynamically from OpenRouter.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <ModelSelector
              label="Generation Model (Answers, RAG & Evaluations)"
              models={models}
              value={genModel}
              onChange={(id) => setGenModel(id)}
              onRefresh={() => apiClient.getModels(true).then(() => refetchCatalog())}
              refreshing={catalogFetching}
              includeMock
            />

            <ModelSelector
              label="Judge Model (Independent Quality Scoring)"
              models={models}
              value={judgeModel}
              onChange={(id) => setJudgeModel(id)}
              includeMock
            />

            {genModel === judgeModel && genModel !== "mock-default" && (
              <Alert variant="warning">
                Same model selected for both generation and judging. For unbiased evaluation, consider choosing a different judge model.
              </Alert>
            )}

            {saveModelsMutation.isError && (
              <Alert variant="error">{(saveModelsMutation.error as Error).message}</Alert>
            )}
            {saveModelsMutation.isSuccess && (
              <Alert variant="success">Session model defaults updated cleanly.</Alert>
            )}

            <Button
              variant="primary"
              disabled={statusData?.credential_source !== "session" || saveModelsMutation.isPending}
              onClick={() => saveModelsMutation.mutate()}
            >
              Save Session Model Defaults
            </Button>

            {isAdvanced && settings && (
              <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3 font-mono text-[11px] text-zinc-600 space-y-1">
                <div>Base URL: {settings.openrouter_base_url}</div>
                <div>Timeout: {settings.llm_timeout_seconds}s · Retries: {settings.openrouter_max_retries}</div>
                <div>SQLite: {settings.database_path}</div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
