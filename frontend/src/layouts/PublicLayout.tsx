import React from "react";
import { Link, NavLink, Outlet } from "react-router-dom";
import { ArrowRight, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function PublicLayout() {
  return (
    <div className="min-h-screen flex flex-col bg-[#FFFFFF] text-slate-900">
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
          <Link to="/" className="flex items-center gap-2.5 group">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white transition-transform duration-150 group-hover:scale-105">
              <ShieldCheck className="h-4.5 w-4.5 text-blue-400" />
            </div>
            <div className="leading-tight">
              <span className="font-semibold tracking-tight text-slate-900">
                AI Eval Studio
              </span>
              <span className="ml-2 hidden rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-medium text-slate-600 sm:inline-block">
                LLM Quality &amp; Safety
              </span>
            </div>
          </Link>

          <nav className="flex items-center gap-2 sm:gap-5">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                cn(
                  "text-sm font-medium transition-colors px-2 py-1 rounded-md",
                  isActive ? "text-blue-600" : "text-slate-600 hover:text-slate-900"
                )
              }
            >
              Product
            </NavLink>
            <NavLink
              to="/about"
              className={({ isActive }) =>
                cn(
                  "text-sm font-medium transition-colors px-2 py-1 rounded-md",
                  isActive ? "text-blue-600" : "text-slate-600 hover:text-slate-900"
                )
              }
            >
              How It Works
            </NavLink>
            <Link to="/app/overview">
              <Button variant="primary" size="sm" className="gap-1.5">
                Open Workspace
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </Link>
          </nav>
        </div>
      </header>

      <main className="flex-1 animate-page-enter">
        <Outlet />
      </main>

      <footer className="border-t border-slate-200/80 bg-slate-50/70">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-8 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div>
            <span className="font-semibold text-slate-700">AI Eval Studio</span> — Test your AI. Measure its quality. Discover its weaknesses.
          </div>
          <div className="flex items-center gap-4">
            <Link to="/about" className="hover:text-slate-900">
              Architecture &amp; Methodology
            </Link>
            <Link to="/app/settings" className="hover:text-slate-900">
              Provider Setup
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
