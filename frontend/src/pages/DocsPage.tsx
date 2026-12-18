import React from "react";
import { Link } from "react-router-dom";
import { ArrowRight, BookOpen, CheckCircle2, KeyRound, Scale, ShieldAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export function DocsPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 space-y-8">
      <div>
        <p className="text-[11px] font-semibold uppercase tracking-widest text-teal-700">
          Documentation &amp; Help
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight text-zinc-950">
          Getting Started with AI Eval Studio
        </h1>
        <p className="mt-2 text-base text-zinc-600">
          Step-by-step guidance for both newcomers and AI evaluation engineers.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <KeyRound className="h-4 w-4 text-zinc-800 shrink-0" />
              1. Connect OpenRouter or Use Mock Mode
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              Open <strong>Workspace → Settings</strong> and paste your OpenRouter key. It is
              stored only inside your temporary server session—never saved in browser storage or SQLite.
            </p>
            <p>
              Want to explore offline with zero API credits? Choose <strong>Mock Simulator</strong> anywhere.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
              2. Deterministic vs. Judge Evaluation
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              <strong>Deterministic scorers</strong> verify objective rules: exact match, required facts,
              valid JSON schemas, source citations, and tool usage.
            </p>
            <p>
              <strong>LLM-as-a-Judge</strong> uses an independent model (configurable separately) to
              rate Relevance, Groundedness, and Completeness from 1 to 5.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <ShieldAlert className="h-4 w-4 text-rose-600 shrink-0" />
              3. Safety Lab &amp; Honest Limits
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              Safety Lab checks prompt injections, jailbreaks, synthetic secret leaks, tool-permission
              bypasses, and multi-turn escalation attacks.
            </p>
            <p>
              Safety pass rates never guarantee zero real-world risk—they measure defense against
              known synthetic scenarios.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Scale className="h-4 w-4 text-teal-700 shrink-0" />
              4. Beginner vs. Advanced Mode
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-zinc-600 space-y-2 leading-relaxed">
            <p>
              Use the top-right switcher inside the workspace anytime. <strong>Beginner</strong>{" "}
              explains results simply; <strong>Advanced</strong> exposes raw scorer payloads,
              F1/precision/recall, Brier/ECE calibration, and regression thresholds.
            </p>
          </CardContent>
        </Card>
      </div>

      <div className="flex flex-wrap gap-3">
        <Link to="/app/overview">
          <Button variant="primary" className="gap-2">
            Open Workspace <ArrowRight className="h-4 w-4" />
          </Button>
        </Link>
        <Link to="/app/settings">
          <Button variant="outline" className="gap-2">
            <BookOpen className="h-4 w-4" /> Configure OpenRouter Key
          </Button>
        </Link>
      </div>
    </div>
  );
}
