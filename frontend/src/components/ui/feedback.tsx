import * as React from "react";
import { cn } from "@/lib/utils";

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      className={cn("skeleton-shimmer rounded-lg bg-zinc-200/70", className)}
      aria-hidden="true"
    />
  );
}

export function Alert({
  variant = "info",
  title,
  children,
  className,
}: {
  variant?: "info" | "warning" | "error" | "success";
  title?: string;
  children: React.ReactNode;
  className?: string;
}) {
  const styles = {
    info: "border-zinc-200 bg-zinc-50 text-zinc-800",
    warning: "border-amber-200/90 bg-amber-50/70 text-amber-950",
    error: "border-rose-200 bg-rose-50/70 text-rose-900",
    success: "border-emerald-200 bg-emerald-50/70 text-emerald-900",
  }[variant];

  return (
    <div
      role={variant === "error" ? "alert" : "status"}
      className={cn("rounded-xl border px-4 py-3 text-xs sm:text-sm leading-relaxed", styles, className)}
    >
      {title && <div className="mb-0.5 font-semibold">{title}</div>}
      <div>{children}</div>
    </div>
  );
}
