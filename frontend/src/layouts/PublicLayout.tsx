import React from "react";
import { Link, NavLink, Outlet } from "react-router-dom";
import { ArrowRight, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function PublicLayout() {
  return (
    <div className="min-h-screen flex flex-col bg-[#FAFAFA] text-zinc-950">
      <header className="sticky top-0 z-40 border-b border-zinc-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <Link to="/" className="flex shrink-0 items-center gap-2.5 group">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-zinc-950 text-white transition-transform duration-150 group-hover:scale-105">
              <ShieldCheck className="h-4 w-4 text-teal-400" />
            </div>
            <div className="flex items-center gap-2">
              <span className="font-semibold tracking-tight text-zinc-950">
                AI Eval Studio
              </span>
              <span className="hidden rounded-full border border-zinc-200 bg-zinc-50 px-2 py-0.5 text-[10px] font-medium text-zinc-600 sm:inline-block">
                v1.0
              </span>
            </div>
          </Link>

          <nav className="flex items-center gap-2 sm:gap-5">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                cn(
                  "text-sm font-medium transition-colors px-2 py-1 rounded-md whitespace-nowrap",
                  isActive ? "text-zinc-950 font-semibold" : "text-zinc-500 hover:text-zinc-950"
                )
              }
            >
              Product
            </NavLink>
            <NavLink
              to="/about"
              className={({ isActive }) =>
                cn(
                  "text-sm font-medium transition-colors px-2 py-1 rounded-md whitespace-nowrap",
                  isActive ? "text-zinc-950 font-semibold" : "text-zinc-500 hover:text-zinc-950"
                )
              }
            >
              About
            </NavLink>
            <NavLink
              to="/docs"
              className={({ isActive }) =>
                cn(
                  "text-sm font-medium transition-colors px-2 py-1 rounded-md whitespace-nowrap hidden xs:inline-block sm:inline-block",
                  isActive ? "text-zinc-950 font-semibold" : "text-zinc-500 hover:text-zinc-950"
                )
              }
            >
              Docs
            </NavLink>
            <Link to="/app/overview" className="shrink-0">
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

      <footer className="border-t border-zinc-200/80 bg-white">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-8 text-xs text-zinc-500 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div>
            <span className="font-semibold text-zinc-900">AI Eval Studio</span> — Test your AI. Measure its quality. Discover its weaknesses.
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <Link to="/about" className="hover:text-zinc-950 transition-colors">
              Architecture
            </Link>
            <Link to="/docs" className="hover:text-zinc-950 transition-colors">
              Documentation
            </Link>
            <Link to="/app/settings" className="hover:text-zinc-950 transition-colors">
              Provider Setup
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
