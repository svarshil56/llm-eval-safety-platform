import React from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Lock, Scale, ShieldAlert, Workflow } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 space-y-10">
      <div>
        <p className="text-[11px] font-semibold uppercase tracking-widest text-teal-700">
          Architecture &amp; Methodology
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight text-zinc-950">
          Built for clarity first, rigorous engineering underneath
        </h1>
        <p className="mt-3 text-base text-zinc-600 leading-relaxed">
          AI Eval Studio pairs a minimal React workspace with a typed Python evaluation
          and safety engine, FastAPI REST layer, dynamic OpenRouter model routing, and SQLite persistence.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Workflow className="h-4 w-4 text-zinc-800 shrink-0" />
              Two Modes, One Truthful Engine
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              <strong>Beginner Mode (default)</strong> translates evaluation scores into plain
              English—telling you whether an answer passed, why it struggled, and what to try next.
            </p>
            <p>
              <strong>Advanced Mode</strong> surfaces full deterministic scorer payloads,
              latency stats, token/cost telemetry, regression thresholds, and failure taxonomy reviews.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Lock className="h-4 w-4 text-emerald-600 shrink-0" />
              Dynamic Keys &amp; Session Isolation
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              Connect your OpenRouter key directly in Settings. Keys live strictly in an ephemeral
              server-side session vault via HttpOnly cookies—never in browser storage or SQLite.
            </p>
            <p>
              Offline <strong>Mock Simulation</strong> runs stay clearly labeled, and live errors
              never fall back silently to fake outputs.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Scale className="h-4 w-4 text-teal-700 shrink-0" />
              Rubric Judging &amp; Human Calibration
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              LLM-as-a-Judge scores Relevance, Groundedness (marked N/A if no context exists), and
              Completeness from 1–5, and compares decisions against human calibration datasets.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-rose-600 shrink-0" />
              Separate Safety Posture
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              Safety Lab tests prompt injection, jailbreaks, synthetic secret leaks, and
              tool-permission boundaries across single and multi-turn conversations—strictly separate from QA accuracy.
            </p>
          </CardContent>
        </Card>
      </div>

      <Card className="bg-zinc-50/80">
        <CardContent className="p-6 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-zinc-950">
              Ready to evaluate your first model?
            </h2>
            <p className="text-sm text-zinc-600">
              Explore persisted runs in Overview or test an example prompt in Model Playground.
            </p>
          </div>
          <Link to="/app/overview" className="shrink-0">
            <Button variant="primary" className="gap-2">
              Open Workspace <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </CardContent>
      </Card>
    </div>
  );
}
