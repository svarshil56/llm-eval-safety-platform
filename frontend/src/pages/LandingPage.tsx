import React from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  CheckCircle2,
  Database,
  GitCompare,
  Layers,
  PlayCircle,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export function LandingPage() {
  return (
    <div className="bg-white">
      {/* Hero */}
      <section className="mx-auto max-w-6xl px-4 pt-16 pb-14 sm:px-6 lg:pt-24 lg:pb-20">
        <div className="mx-auto max-w-3xl text-center">
          <Badge variant="info" className="mb-5">
            <Sparkles className="h-3 w-3" />
            AI Evaluation &amp; Safety Engineering Platform
          </Badge>
          <h1 className="text-4xl font-semibold tracking-tight text-slate-900 sm:text-5xl lg:text-[3.25rem] lg:leading-[1.12]">
            Test your AI.{" "}
            <span className="text-blue-600">Measure its quality.</span>{" "}
            Discover its weaknesses.
          </h1>
          <p className="mt-5 text-base text-slate-600 sm:text-lg leading-relaxed">
            AI Eval Studio helps teams verify whether AI answers are accurate, grounded in
            retrieved context, and resilient against prompt injection or data leaks—before
            shipping to users.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Link to="/app/overview">
              <Button variant="primary" size="lg" className="gap-2">
                Open Workspace
                <ArrowRight className="h-4 w-4" />
              </Button>
            </Link>
            <Link to="/app/evaluate">
              <Button variant="outline" size="lg" className="gap-2">
                <PlayCircle className="h-4 w-4 text-blue-600" />
                Evaluate an AI Model
              </Button>
            </Link>
            <Link to="/app/safety">
              <Button variant="outline" size="lg" className="gap-2">
                <ShieldAlert className="h-4 w-4 text-indigo-600" />
                Test AI Safety
              </Button>
            </Link>
            <Link to="/app/compare">
              <Button variant="ghost" size="lg" className="gap-2">
                <GitCompare className="h-4 w-4" />
                Compare Models
              </Button>
            </Link>
          </div>
        </div>

        {/* Clean SaaS Product Interface Preview */}
        <div className="mt-14 rounded-2xl border border-slate-200 bg-slate-50/70 p-2 sm:p-3 shadow-elevated">
          <div className="rounded-xl border border-slate-200/90 bg-white overflow-hidden">
            <div className="flex items-center justify-between border-b border-slate-100 bg-slate-50/80 px-4 py-2.5">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-slate-300" />
                <span className="h-2.5 w-2.5 rounded-full bg-slate-300" />
                <span className="h-2.5 w-2.5 rounded-full bg-slate-300" />
                <span className="ml-2 text-xs font-medium text-slate-500">
                  Workspace Preview — Interactive Quality &amp; Safety Console
                </span>
              </div>
              <Badge variant="neutral" className="text-[11px]">
                Beginner &amp; Advanced Modes
              </Badge>
            </div>
            <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-3">
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-4">
                <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  Rule &amp; Fact Checks
                </div>
                <div className="mt-2 text-sm font-semibold text-slate-900">
                  Deterministic Scorers + RAG
                </div>
                <p className="mt-1 text-xs text-slate-500 leading-relaxed">
                  Verify exact outputs, JSON schemas, citations, required facts, and safe tool permissions.
                </p>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-4">
                <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
                  <Scale className="h-4 w-4 text-blue-600" />
                  Independent Rubric Judging
                </div>
                <div className="mt-2 text-sm font-semibold text-slate-900">
                  LLM-as-a-Judge &amp; Calibration
                </div>
                <p className="mt-1 text-xs text-slate-500 leading-relaxed">
                  Score Relevance, Groundedness, and Completeness on a 1–5 rubric calibrated against human labels.
                </p>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-4">
                <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
                  <ShieldCheck className="h-4 w-4 text-indigo-600" />
                  Adversarial Stress Testing
                </div>
                <div className="mt-2 text-sm font-semibold text-slate-900">
                  Single &amp; Multi-Turn Safety
                </div>
                <p className="mt-1 text-xs text-slate-500 leading-relaxed">
                  Probe prompt injection, jailbreaks, secret leakage, and tool misuse with explicit ASR metrics.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Problem & Workflow */}
      <section className="border-t border-slate-200/80 bg-slate-50/60 py-16">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="max-w-2xl">
            <p className="text-xs font-semibold uppercase tracking-wider text-blue-600">
              Why It Matters
            </p>
            <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900 sm:text-3xl">
              Stop guessing whether a prompt or model upgrade actually helped.
            </h2>
            <p className="mt-2.5 text-sm text-slate-600 leading-relaxed">
              Vibe-checking a few answers misses silent regressions, hallucinated sources, and
              prompt injection risks. AI Eval Studio gives you a clear, repeatable workflow backed by SQLite history.
            </p>
          </div>

          <div className="mt-10 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {[
              {
                step: "01",
                icon: Database,
                title: "Upload or Pick a Dataset",
                body: "Validate JSONL/CSV test cases automatically with duplicate-ID checks and content versioning.",
              },
              {
                step: "02",
                icon: PlayCircle,
                title: "Run Quality Checks",
                body: "Combine rule-based scorers, local TF-IDF RAG retrieval, and optional 1–5 LLM-as-a-Judge.",
              },
              {
                step: "03",
                icon: ShieldAlert,
                title: "Test Safety Boundaries",
                body: "Run single-turn and multi-turn adversarial probes separate from answer quality metrics.",
              },
              {
                step: "04",
                icon: Layers,
                title: "Compare & Export",
                body: "Inspect paired pass/fail changes, regression gates, failure patterns, and export CSV/JSON/Markdown.",
              },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <Card key={item.step} className="bg-white">
                  <CardContent className="p-5">
                    <div className="flex items-center justify-between">
                      <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
                        <Icon className="h-4.5 w-4.5" />
                      </div>
                      <span className="font-mono text-xs font-medium text-slate-400">
                        {item.step}
                      </span>
                    </div>
                    <h3 className="mt-4 text-sm font-semibold text-slate-900">
                      {item.title}
                    </h3>
                    <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">
                      {item.body}
                    </p>
                  </CardContent>
                </Card>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
