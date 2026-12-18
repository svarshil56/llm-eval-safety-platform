import React, { useMemo, useState } from "react";
import { RefreshCw, Search } from "lucide-react";
import type { ModelCatalogItem } from "@/types/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input, Select } from "@/components/ui/input";

export function ModelSelector({
  label,
  models,
  value,
  onChange,
  onRefresh,
  refreshing = false,
  includeMock = true,
  allowCustomSlug = true,
}: {
  label: string;
  models: ModelCatalogItem[];
  value: string;
  onChange: (modelId: string, provider: string) => void;
  onRefresh?: () => void;
  refreshing?: boolean;
  includeMock?: boolean;
  allowCustomSlug?: boolean;
}) {
  const [query, setQuery] = useState("");
  const [freeOnly, setFreeOnly] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return models.filter((m) => {
      if (!includeMock && m.is_mock) return false;
      if (freeOnly && !m.is_free) return false;
      if (!q) return true;
      return (
        m.id.toLowerCase().includes(q) ||
        (m.name ?? m.label).toLowerCase().includes(q) ||
        m.provider.toLowerCase().includes(q)
      );
    });
  }, [models, query, freeOnly, includeMock]);

  const selectedMeta = useMemo(
    () => models.find((m) => m.id === value) ?? null,
    [models, value]
  );

  return (
    <div className="space-y-2.5 rounded-xl border border-zinc-200/90 bg-zinc-50/70 p-3.5 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="text-xs font-semibold text-zinc-900">{label}</label>
        <div className="flex items-center gap-2">
          <label className="flex items-center gap-1.5 text-[11px] text-zinc-600 cursor-pointer">
            <input
              type="checkbox"
              checked={freeOnly}
              onChange={(e) => setFreeOnly(e.target.checked)}
              className="rounded border-zinc-300 text-zinc-900"
            />
            Free models only
          </label>
          {onRefresh && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-7 px-2 text-xs"
              disabled={refreshing}
              onClick={onRefresh}
              title="Refresh OpenRouter /models catalog"
            >
              <RefreshCw className={`h-3 w-3 ${refreshing ? "animate-spin" : ""}`} />
            </Button>
          )}
        </div>
      </div>

      <div className="relative">
        <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-zinc-400" />
        <Input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search OpenRouter models by name, provider, or ID..."
          className="pl-8 bg-white text-xs h-8"
        />
      </div>

      <Select
        value={filtered.some((m) => m.id === value) ? value : ""}
        onChange={(e) => {
          const id = e.target.value;
          const match = models.find((m) => m.id === id);
          onChange(id, match?.provider ?? "openrouter");
        }}
        className="text-xs"
      >
        {!filtered.some((m) => m.id === value) && value && (
          <option value="">Custom: {value}</option>
        )}
        {filtered.slice(0, 150).map((m) => (
          <option key={`${m.provider}-${m.id}`} value={m.id}>
            {m.is_mock
              ? "Mock Simulator (Offline Free)"
              : `${m.name ?? m.id} [${m.id}]${m.is_free ? " · Free" : ""}`}
          </option>
        ))}
      </Select>

      {allowCustomSlug && (
        <Input
          value={value}
          onChange={(e) =>
            onChange(e.target.value, e.target.value === "mock-default" ? "mock" : "openrouter")
          }
          placeholder="Or type any OpenRouter model slug (e.g. openai/gpt-4o-mini)"
          className="font-mono text-xs h-8 bg-white"
        />
      )}

      {selectedMeta && (
        <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[11px] text-zinc-600">
          <Badge variant={selectedMeta.is_free ? "success" : "neutral"}>
            {selectedMeta.is_mock
              ? "Offline Mock"
              : selectedMeta.is_free
              ? "Free Tier"
              : selectedMeta.prompt_price_per_million !== null &&
                selectedMeta.prompt_price_per_million !== undefined
              ? `$${selectedMeta.prompt_price_per_million}/1M in · $${selectedMeta.completion_price_per_million ?? "?"}/1M out`
              : "Paid / Variable"}
          </Badge>
          {selectedMeta.context_length && (
            <Badge variant="neutral">
              {Math.round(selectedMeta.context_length / 1000)}K context
            </Badge>
          )}
          {selectedMeta.supports_json_mode && <Badge variant="indigo">JSON mode</Badge>}
          {selectedMeta.supports_tools && <Badge variant="neutral">Tools</Badge>}
          {selectedMeta.requires_api_key && !selectedMeta.available && (
            <Badge variant="warning">Connect API key in Settings</Badge>
          )}
        </div>
      )}
    </div>
  );
}
