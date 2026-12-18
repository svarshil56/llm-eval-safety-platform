import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatPercent(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "Unavailable";
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatLatency(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "Unavailable";
  if (val < 1000) return `${val.toFixed(1)} ms`;
  return `${(val / 1000).toFixed(2)} s`;
}

export function formatUsd(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "Not supplied";
  return `$${val.toFixed(6)}`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return "—";
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return iso;
    return dt.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
