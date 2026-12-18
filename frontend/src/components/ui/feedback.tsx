import * as React from "react";
import { cn } from "@/lib/utils";

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      className={cn("skeleton-shimmer rounded-lg bg-slate-200/70", className)}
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
    info: "border-blue-200/80 bg-blue-50/70 text-blue-900",
    warning: "border-amber-200/80 bg-amber-50/80 text-amber-900",
    error: "border-rose-200/90 bg-rose-50/80 text-rose-900",
    success: "border-emerald-200/80 bg-emerald-50/80 text-emerald-900",
  }[variant];

  return (
    <div
      role={variant === "error" ? "alert" : "status"}
      className={cn("rounded-xl border px-4 py-3 text-sm leading-relaxed", styles, className)}
    >
      {title && <div className="mb-0.5 font-semibold">{title}</div>}
      <div>{children}</div>
    </div>
  );
}
