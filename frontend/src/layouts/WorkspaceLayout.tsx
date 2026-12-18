import React, { useState } from "react";
import { Link, NavLink, Outlet } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  Database,
  FileText,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  Menu,
  PlayCircle,
  Settings as SettingsIcon,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import { apiClient } from "@/services/apiClient";
import { useUserMode } from "@/hooks/useUserMode";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { to: "/app/overview", label: "Overview", icon: LayoutDashboard },
  { to: "/app/evaluate", label: "Evaluate", icon: PlayCircle },
  { to: "/app/safety", label: "AI Safety", icon: ShieldAlert },
  { to: "/app/compare", label: "Compare", icon: GitCompare },
  { to: "/app/datasets", label: "Datasets", icon: Database },
  { to: "/app/experiments", label: "Experiments", icon: FlaskConical },
  { to: "/app/reports", label: "Reports", icon: FileText },
  { to: "/app/settings", label: "Settings", icon: SettingsIcon },
];

export function WorkspaceLayout() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { mode, setMode } = useUserMode();

  const { data: health, isLoading: healthLoading } = useQuery({
    queryKey: ["health"],
    queryFn: apiClient.getHealth,
    retry: 1,
    staleTime: 15_000,
  });

  const navContent = (
    <div className="flex h-full flex-col justify-between">
      <div>
        <Link
          to="/"
          className="flex items-center gap-2.5 px-3 py-4 border-b border-slate-200/80"
          onClick={() => setMobileOpen(false)}
        >
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
            <ShieldCheck className="h-4.5 w-4.5 text-blue-400" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-slate-900">
              AI Eval Studio
            </div>
            <div className="text-[11px] text-slate-500">Quality &amp; Safety</div>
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
                      ? "bg-blue-50 text-blue-700 shadow-2xs"
                      : "text-slate-600 hover:bg-slate-100/80 hover:text-slate-900"
                  )
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>
      </div>

      <div className="p-3 border-t border-slate-200/80 space-y-2.5">
        <div className="rounded-lg border border-slate-200/80 bg-slate-50/90 p-2.5 text-xs">
          <div className="flex items-center justify-between text-slate-500 mb-1">
            <span className="font-medium">Engine Status</span>
            {healthLoading ? (
              <span className="h-2 w-2 rounded-full bg-slate-300 animate-pulse" />
            ) : health?.status === "ok" ? (
              <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                <Activity className="h-3 w-3" /> Ready
              </span>
            ) : (
              <span className="text-amber-700 font-medium">Offline</span>
            )}
          </div>
          {health && (
            <div className="space-y-0.5 text-[11px] text-slate-600">
              <div className="flex justify-between">
                <span>Mode</span>
                <span className="font-mono font-medium text-slate-800">
                  {health.effective_provider_mode}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span>Model</span>
                <span className="font-mono truncate max-w-[125px]" title={health.main_model}>
                  {health.main_model}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:flex lg:w-60 lg:flex-col border-r border-slate-200/80 bg-white">
        {navContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/30 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 flex w-64 flex-col bg-white border-r border-slate-200">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded-md p-1 text-slate-500 hover:bg-slate-100"
              aria-label="Close navigation"
            >
              <X className="h-4 w-4" />
            </button>
            {navContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex flex-col lg:pl-60 min-w-0">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-slate-200/80 bg-white/90 px-4 backdrop-blur-md sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <span className="text-xs font-medium text-slate-500 hidden sm:inline">
              Test your AI · Measure its quality · Discover its weaknesses
            </span>
          </div>

          {/* Beginner / Advanced Global Experience Switcher */}
          <div
            className="inline-flex items-center rounded-lg border border-slate-200 bg-slate-100/80 p-0.5"
            role="group"
            aria-label="Experience mode switcher"
          >
            <button
              type="button"
              onClick={() => setMode("beginner")}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-all",
                mode === "beginner"
                  ? "bg-white text-slate-900 shadow-card"
                  : "text-slate-600 hover:text-slate-900"
              )}
            >
              <Sparkles className="h-3.5 w-3.5 text-blue-600" />
              Beginner
            </button>
            <button
              type="button"
              onClick={() => setMode("advanced")}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-all",
                mode === "advanced"
                  ? "bg-white text-slate-900 shadow-card"
                  : "text-slate-600 hover:text-slate-900"
              )}
            >
              <Wrench className="h-3.5 w-3.5 text-indigo-600" />
              Advanced
            </button>
          </div>
        </header>

        <main className="flex-1 mx-auto w-full max-w-6xl px-4 py-6 sm:px-6 lg:px-8 animate-page-enter">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
