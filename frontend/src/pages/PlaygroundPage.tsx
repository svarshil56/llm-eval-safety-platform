import React, { useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { GitCompare, Loader2, Play } from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { formatLatency, formatUsd } from "@/lib/utils";
import type { PlaygroundOutputItem, ProviderMode } from "@/types/api";
import { ModelSelector } from "@/components/common/ModelSelector";
import {
  PageHeader,
  ResultOriginBadge,
  TabsBar,
} from "@/components/common/StudioComponents";
import { Alert } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Select, Textarea } from "@/components/ui/input";

export function PlaygroundPage() {
  const { isBeginner, isAdvanced } = useUserMode();
  const [tab, setTab] = useState<"single" | "compare">("single");
  const [systemPrompt, setSystemPrompt] = useState(
    "You are a concise, accurate technical assistant."
  );
  const [prompt, setPrompt] = useState(
    "Explain the difference between HTTP 201 and HTTP 200 in two sentences."
  );
  const [temperature, setTemperature] = useState(0);
  const [maxTokens, setMaxTokens] = useState(256);

  const [singleMode, setSingleMode] = useState<ProviderMode>("mock");
  const [singleModel, setSingleModel] = useState("mock-default");

  const [leftMode, setLeftMode] = useState<ProviderMode>("mock");
  const [leftModel, setLeftModel] = useState("mock-default");
  const [rightMode, setRightMode] = useState<ProviderMode>("mock");
  const [rightModel, setRightModel] = useState("mock-default");

  const { data: statusData } = useQuery({
    queryKey: ["provider-status"],
    queryFn: apiClient.getProviderStatus,
  });
  const { data: catalog } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiClient.getModels(false),
  });

  useEffect(() => {
    if (statusData?.connected && statusData.provider) {
      setSingleMode(statusData.provider);
      setLeftMode(statusData.provider);
      if (statusData.generation_model) {
        setSingleModel(statusData.generation_model);
        setLeftModel(statusData.generation_model);
      }
      if (statusData.judge_model) {
        setRightMode(statusData.provider);
        setRightModel(statusData.judge_model);
      }
    }
  }, [statusData]);

  const singleMutation = useMutation({
    mutationFn: () =>
      apiClient.playgroundGenerate({
        provider_mode: singleMode,
        model_name: singleModel === "mock-default" ? undefined : singleModel,
        system_prompt: systemPrompt,
        prompt,
        temperature,
        max_tokens: maxTokens,
      }),
  });

  const compareMutation = useMutation({
    mutationFn: () =>
      apiClient.playgroundCompare({
        prompt,
        system_prompt: systemPrompt,
        temperature,
        max_tokens: maxTokens,
        left_provider_mode: leftMode,
        left_model: leftModel === "mock-default" ? undefined : leftModel,
        right_provider_mode: rightMode,
        right_model: rightModel === "mock-default" ? undefined : rightModel,
      }),
  });

  const models = catalog?.models ?? [];

  const renderOutputCard = (title: string, out: PlaygroundOutputItem) => (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle className="text-sm">{title}</CardTitle>
          <ResultOriginBadge provider={out.provider} model={out.model} isMock={out.is_mock} />
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        {out.error ? (
          <Alert variant="error" title="Provider error">
            {out.error}
          </Alert>
        ) : (
          <div className="rounded-lg border border-zinc-200 bg-zinc-50/70 p-4 text-sm text-zinc-800 whitespace-pre-wrap leading-relaxed">
            {out.content}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-600">
          <Badge variant="neutral">Latency: {formatLatency(out.latency_ms)}</Badge>
          <Badge variant="neutral">
            Tokens:{" "}
            {out.total_tokens !== null
              ? `${out.prompt_tokens ?? "?"} in + ${out.completion_tokens ?? "?"} out = ${out.total_tokens}`
              : "Unavailable"}
          </Badge>
          <Badge variant="neutral">
            Cost:{" "}
            {out.cost_usd !== null
              ? `${formatUsd(out.cost_usd)} (${out.cost_source})`
              : "Unavailable"}
          </Badge>
        </div>
      </CardContent>
    </Card>
  );

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Interactive Sandbox"
        title="Model Playground"
        description={
          isBeginner
            ? "Experiment freely with any connected model or compare two models side-by-side on the exact same prompt."
            : "Test system instructions, inspect raw latency/token/cost telemetry, and run side-by-side generation comparisons."
        }
      />

      <TabsBar
        active={tab}
        onChange={setTab}
        items={[
          { id: "single", label: "Single Model" },
          { id: "compare", label: "Compare 2 Models" },
        ]}
      />

      <Card>
        <CardContent className="p-5 space-y-4">
          {tab === "single" ? (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-4 space-y-2">
                <label className="block text-xs font-medium text-zinc-700">Provider Mode</label>
                <Select
                  value={singleMode}
                  onChange={(e) => {
                    const next = e.target.value as ProviderMode;
                    setSingleMode(next);
                    if (next === "mock") setSingleModel("mock-default");
                  }}
                >
                  <option value="mock">Mock (Offline Free)</option>
                  <option value="openrouter">OpenRouter</option>
                  <option value="openai_compatible">OpenAI-Compatible</option>
                </Select>
              </div>
              <div className="lg:col-span-8 min-w-0">
                <ModelSelector
                  label="Selected Model"
                  models={models}
                  value={singleModel}
                  onChange={(id, prov) => {
                    setSingleModel(id);
                    if (prov === "mock") setSingleMode("mock");
                    else if (prov === "openrouter") setSingleMode("openrouter");
                  }}
                />
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <ModelSelector
                label="Left Model (A)"
                models={models}
                value={leftModel}
                onChange={(id, prov) => {
                  setLeftModel(id);
                  setLeftMode(prov === "mock" ? "mock" : "openrouter");
                }}
              />
              <ModelSelector
                label="Right Model (B)"
                models={models}
                value={rightModel}
                onChange={(id, prov) => {
                  setRightModel(id);
                  setRightMode(prov === "mock" ? "mock" : "openrouter");
                }}
              />
            </div>
          )}

          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-700">
              System Instructions
            </label>
            <Input value={systemPrompt} onChange={(e) => setSystemPrompt(e.target.value)} />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-700">Prompt</label>
            <Textarea
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Write any prompt to test..."
            />
          </div>

          {isAdvanced && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 max-w-md">
              <div>
                <label className="mb-1 block text-xs text-zinc-600">
                  Temperature ({temperature})
                </label>
                <Input
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-zinc-600">Max Tokens</label>
                <Input
                  type="number"
                  min={16}
                  max={8192}
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value) || 256)}
                />
              </div>
            </div>
          )}

          <div className="flex justify-end">
            {tab === "single" ? (
              <Button
                variant="primary"
                disabled={!prompt.trim() || singleMutation.isPending}
                onClick={() => singleMutation.mutate()}
              >
                {singleMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Generating...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" /> Send Prompt
                  </>
                )}
              </Button>
            ) : (
              <Button
                variant="primary"
                disabled={!prompt.trim() || compareMutation.isPending}
                onClick={() => compareMutation.mutate()}
              >
                {compareMutation.isPending ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Comparing Models...
                  </>
                ) : (
                  <>
                    <GitCompare className="h-4 w-4" /> Compare Side-by-Side
                  </>
                )}
              </Button>
            )}
          </div>
        </CardContent>
      </Card>

      {tab === "single" && singleMutation.isError && (
        <Alert variant="error" title="Generation failed">
          {(singleMutation.error as Error).message}
        </Alert>
      )}
      {tab === "single" && singleMutation.data && renderOutputCard("Generated Response", singleMutation.data)}

      {tab === "compare" && compareMutation.data && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {renderOutputCard("Model A Response", compareMutation.data.left)}
          {renderOutputCard("Model B Response", compareMutation.data.right)}
        </div>
      )}
    </div>
  );
}
