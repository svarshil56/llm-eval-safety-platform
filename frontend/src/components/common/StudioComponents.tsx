import * as React from "react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/feedback";
import { cn } from "@/lib/utils";

export function PageHeader({
  title,
  description,
  actions,
  eyebrow,
}: {
  title: string;
  description: string;
  actions?: React.ReactNode;
  eyebrow?: string;
}) {
  return (
    <div className="space-y-4 border-b border-zinc-200/80 pb-5">
      <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
        <div className="min-w-0 flex-1">
          {eyebrow && (
            <p className="mb-1 text-[11px] font-semibold uppercase tracking-widest text-teal-700">
              {eyebrow}
            </p>
          )}
          <h1 className="text-2xl font-semibold tracking-tight text-zinc-950">
            {title}
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-zinc-500 leading-relaxed">
            {description}
          </p>
        </div>
        {actions && (
          <div className="flex shrink-0 flex-wrap items-center gap-2 pt-1">
            {actions}
          </div>
        )}
      </div>
    </div>
  );
}

export function StatCard({
  label,
  value,
  hint,
  icon,
  tone = "default",
}: {
  label: string;
  value: React.ReactNode;
  hint?: string;
  icon?: React.ReactNode;
  tone?: "default" | "success" | "warning" | "danger" | "brand";
}) {
  const accent = {
    default: "text-zinc-400",
    success: "text-emerald-600",
    warning: "text-amber-600",
    danger: "text-rose-600",
    brand: "text-teal-700",
  }[tone];

  return (
    <Card className="hover:border-zinc-300 transition-colors">
      <CardContent className="p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-zinc-500 truncate">{label}</span>
          {icon && <span className={cn("shrink-0", accent)}>{icon}</span>}
        </div>
        <div className="mt-2 text-2xl font-semibold tracking-tight text-zinc-950 tabular-nums">
          {value}
        </div>
        {hint && <p className="mt-1.5 text-xs text-zinc-500 leading-snug">{hint}</p>}
      </CardContent>
    </Card>
  );
}

export function ResultOriginBadge({
  provider,
  model,
  isMock,
  runId,
}: {
  provider: string;
  model: string;
  isMock: boolean;
  runId?: string;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Badge variant={isMock ? "neutral" : "success"}>
        <span
          className={cn(
            "h-1.5 w-1.5 rounded-full",
            isMock ? "bg-zinc-500" : "bg-emerald-600"
          )}
        />
        {isMock ? "Mock Simulation" : "Real Model Result"}
      </Badge>
      <Badge variant="neutral" className="font-mono text-[11px] max-w-full truncate">
        {provider} · {model}
      </Badge>
      {runId && (
        <Badge variant="neutral" className="font-mono text-[11px]">
          {runId}
        </Badge>
      )}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-zinc-300 bg-white px-6 py-12 text-center">
      {icon && (
        <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-full bg-zinc-100 text-zinc-600">
          {icon}
        </div>
      )}
      <h3 className="text-sm font-semibold text-zinc-950">{title}</h3>
      <p className="mt-1 max-w-md text-sm text-zinc-500">{description}</p>
      {action && <div className="mt-4 flex flex-wrap justify-center gap-2">{action}</div>}
    </div>
  );
}

export function DashboardSkeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <Card key={i}>
            <CardContent className="p-5 space-y-3">
              <Skeleton className="h-3.5 w-24" />
              <Skeleton className="h-7 w-20" />
              <Skeleton className="h-3 w-32" />
            </CardContent>
          </Card>
        ))}
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {Array.from({ length: Math.min(rows, 2) }).map((_, i) => (
          <Card key={i}>
            <CardContent className="p-5 space-y-3">
              <Skeleton className="h-4 w-40" />
              <Skeleton className="h-52 w-full" />
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}

export function TabsBar<T extends string>({
  items,
  active,
  onChange,
}: {
  items: Array<{ id: T; label: string; badge?: string }>;
  active: T;
  onChange: (id: T) => void;
}) {
  return (
    <div
      role="tablist"
      className="flex flex-wrap items-center gap-1.5 rounded-xl border border-zinc-200/90 bg-zinc-100/80 p-1 w-fit max-w-full"
    >
      {items.map((item) => {
        const isActive = item.id === active;
        return (
          <button
            key={item.id}
            role="tab"
            type="button"
            aria-selected={isActive}
            onClick={() => onChange(item.id)}
            className={cn(
              "inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3.5 py-1.5 text-xs sm:text-sm font-medium transition-all duration-150 ease-out",
              isActive
                ? "bg-white text-zinc-950 shadow-card"
                : "text-zinc-600 hover:text-zinc-950"
            )}
          >
            <span>{item.label}</span>
            {item.badge && (
              <span
                className={cn(
                  "rounded-full px-1.5 py-0.5 text-[10px] font-semibold",
                  isActive ? "bg-zinc-900 text-white" : "bg-zinc-200 text-zinc-700"
                )}
              >
                {item.badge}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
