import React from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Check, Lock, Scale, ShieldAlert, Workflow } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 space-y-10">
      <div>
        <p className="text-xs font-semibold uppercase tracking-wider text-blue-600">
          Architecture &amp; Methodology
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight text-slate-900">
          Built for clarity first, rigorous engineering underneath
        </h1>
        <p className="mt-3 text-base text-slate-600 leading-relaxed">
          AI Eval Studio pairs an accessible React workspace with a typed Python evaluation
          and safety engine, FastAPI REST layer, OpenRouter model routing, and SQLite persistence.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Workflow className="h-4.5 w-4.5 text-blue-600" />
              Two Modes, One Truthful Engine
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-slate-600 space-y-2 leading-relaxed">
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
              <Lock className="h-4.5 w-4.5 text-emerald-600" />
              Honest Results &amp; Backend-Only Secrets
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-slate-600 space-y-2 leading-relaxed">
            <p>
              API keys live exclusively in <code className="text-xs bg-slate-100 px-1 py-0.5 rounded">.env</code> on
              the FastAPI server—never in browser storage or client bundles.
            </p>
            <p>
              Offline <strong>Mock Simulation</strong> runs remain clearly badged, and live
              OpenRouter failures surface real errors rather than silently falling back to fake data.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Scale className="h-4.5 w-4.5 text-indigo-600" />
              Rubric Judging &amp; Human Calibration
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-slate-600 space-y-2 leading-relaxed">
            <p>
              LLM-as-a-Judge scores Relevance, Groundedness (marked N/A if no context exists), and
              Completeness from 1–5, and compares decisions against human calibration datasets.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <ShieldAlert className="h-4.5 w-4.5 text-rose-600" />
              Separate Safety Posture
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-slate-600 space-y-2 leading-relaxed">
            <p>
              Safety suites test prompt injection, jailbreaks, synthetic secret leaks, and
              tool-permission boundaries across single and multi-turn conversations—never blended
              with ordinary QA accuracy.
            </p>
          </CardContent>
        </Card>
      </div>

      <Card className="border-slate-200 bg-slate-50/70">
        <CardContent className="p-6 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-slate-900">
              Ready to evaluate your first model?
            </h2>
            <p className="text-sm text-slate-600">
              Explore persisted runs in the Workspace Overview or test an example prompt in seconds.
            </p>
          </div>
          <Link to="/app/overview">
            <Button variant="primary" className="gap-2">
              Open Workspace <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </CardContent>
      </Card>
    </div>
  );
}
