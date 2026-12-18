import React, { useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { useIsFetching, useQuery } from "@tanstack/react-query";
import {
  Activity,
  ChevronRight,
  Database,
  FileText,
  FlaskConical,
  GitCompare,
  KeyRound,
  LayoutDashboard,
  Menu,
  PlayCircle,
  Scale,
  Settings as SettingsIcon,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Wrench,
  X,
} from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { to: "/app/overview", label: "Overview", icon: LayoutDashboard },
  { to: "/app/playground", label: "Model Playground", icon: Terminal },
  { to: "/app/evaluate", label: "Evaluate", icon: PlayCircle },
  { to: "/app/judge-reliability", label: "Judge Reliability", icon: Scale },
  { to: "/app/safety", label: "Safety Lab", icon: ShieldAlert },
  { to: "/app/compare", label: "Compare Models", icon: GitCompare },
  { to: "/app/datasets", label: "Datasets", icon: Database },
  { to: "/app/experiments", label: "Experiments", icon: FlaskConical },
  { to: "/app/reports", label: "Reports", icon: FileText },
  { to: "/app/settings", label: "Settings", icon: SettingsIcon },
];

export function WorkspaceLayout() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { mode, setMode } = useUserMode();
  const location = useLocation();
  const isFetching = useIsFetching();

  const currentNav =
    NAV_ITEMS.find((n) => location.pathname.startsWith(n.to)) ?? NAV_ITEMS[0];

  const { data: health, isLoading: healthLoading } = useQuery({
    queryKey: ["health"],
    queryFn: apiClient.getHealth,
    retry: 1,
    staleTime: 15_000,
  });

  const { data: providerStatus } = useQuery({
    queryKey: ["provider-status"],
    queryFn: apiClient.getProviderStatus,
    retry: 1,
    staleTime: 15_000,
  });

  const navContent = (
    <div className="flex h-full flex-col justify-between bg-white">
      <div>
        <Link
          to="/"
          className="flex items-center gap-2.5 px-4 py-4 border-b border-zinc-200/80"
          onClick={() => setMobileOpen(false)}
        >
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-zinc-950 text-white">
            <ShieldCheck className="h-4 w-4 text-teal-400" />
          </div>
          <div className="min-w-0">
            <div className="text-sm font-semibold tracking-tight text-zinc-950 truncate">
              AI Eval Studio
            </div>
            <div className="text-[11px] text-zinc-500">Quality &amp; Safety</div>
          </div>
        </Link>

        <nav className="mt-4 space-y-1 px-2.5" aria-label="Workspace navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  cn(
                    "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-all duration-150",
                    isActive
                      ? "bg-zinc-900 text-white shadow-card"
                      : "text-zinc-600 hover:bg-zinc-100 hover:text-zinc-950"
                  )
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </NavLink>
            );
          })}
        </nav>
      </div>

      <div className="p-3 border-t border-zinc-200/80">
        <Link
          to="/app/settings"
          onClick={() => setMobileOpen(false)}
          className="block rounded-lg border border-zinc-200 bg-zinc-50/90 p-2.5 text-xs hover:border-zinc-400 transition-colors"
        >
          <div className="flex items-center justify-between text-zinc-500 mb-1">
            <span className="font-medium inline-flex items-center gap-1">
              <KeyRound className="h-3 w-3 shrink-0" /> Provider
            </span>
            {healthLoading ? (
              <span className="h-2 w-2 rounded-full bg-zinc-300 animate-pulse" />
            ) : providerStatus?.connected ? (
              <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                <Activity className="h-3 w-3 shrink-0" /> {providerStatus.masked_key}
              </span>
            ) : (
              <span className="text-zinc-700 font-medium">Offline Mock</span>
            )}
          </div>
          {health && (
            <div className="space-y-0.5 text-[11px] text-zinc-600">
              <div className="flex justify-between gap-2">
                <span>Gen</span>
                <span className="font-mono truncate max-w-[130px]" title={health.main_model}>
                  {health.main_model}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span>Judge</span>
                <span className="font-mono truncate max-w-[130px]" title={health.judge_model}>
                  {health.judge_model}
                </span>
              </div>
            </div>
          )}
        </Link>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#FAFAFA] text-zinc-950 flex">
      <aside className="hidden lg:fixed lg:inset-y-0 lg:flex lg:w-60 lg:flex-col border-r border-zinc-200/80 bg-white">
        {navContent}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-zinc-950/30 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 flex w-64 flex-col bg-white border-r border-zinc-200">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded-md p-1 text-zinc-500 hover:bg-zinc-100"
              aria-label="Close navigation"
            >
              <X className="h-4 w-4" />
            </button>
            {navContent}
          </aside>
        </div>
      )}

      <div className="flex-1 flex flex-col lg:pl-60 min-w-0">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-zinc-200/80 bg-white/90 px-4 backdrop-blur-md sm:px-6 relative">
          {isFetching > 0 && (
            <div className="absolute inset-x-0 top-0 h-0.5 overflow-hidden bg-zinc-100">
              <div className="h-full w-1/2 bg-zinc-900 animate-progress-slide" />
            </div>
          )}

          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-zinc-200 p-1.5 text-zinc-600 hover:bg-zinc-100 lg:hidden shrink-0"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1.5 text-xs">
              <Link to="/" className="text-zinc-400 hover:text-zinc-800 hidden sm:inline shrink-0">
                AI Eval Studio
              </Link>
              <ChevronRight className="h-3.5 w-3.5 text-zinc-300 hidden sm:inline shrink-0" />
              <span className="font-medium text-zinc-800 truncate">{currentNav.label}</span>
            </nav>
          </div>

          <div
            className="inline-flex shrink-0 items-center rounded-lg border border-zinc-200 bg-zinc-100/80 p-0.5"
            role="group"
            aria-label="Experience mode switcher"
          >
            <button
              type="button"
              onClick={() => setMode("beginner")}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-all",
                mode === "beginner"
                  ? "bg-white text-zinc-950 shadow-card"
                  : "text-zinc-500 hover:text-zinc-950"
              )}
            >
              Beginner
            </button>
            <button
              type="button"
              onClick={() => setMode("advanced")}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-all",
                mode === "advanced"
                  ? "bg-white text-zinc-950 shadow-card"
                  : "text-zinc-500 hover:text-zinc-950"
              )}
            >
              <Wrench className="h-3 w-3" />
              Advanced
            </button>
          </div>
        </header>

        <main key={location.pathname} className="flex-1 mx-auto w-full max-w-6xl px-4 py-6 sm:px-6 lg:px-8 animate-page-enter">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
