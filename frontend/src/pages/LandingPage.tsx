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
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export function LandingPage() {
  return (
    <div className="bg-[#FAFAFA]">
      {/* Hero */}
      <section className="mx-auto max-w-5xl px-4 pt-16 pb-14 sm:px-6 lg:pt-24 lg:pb-20">
        <div className="mx-auto max-w-3xl text-center">
          <Badge variant="neutral" className="mb-5 bg-white">
            AI Evaluation &amp; Safety Engineering Platform
          </Badge>
          <h1 className="text-4xl font-semibold tracking-tight text-zinc-950 sm:text-5xl lg:text-[3.25rem] lg:leading-[1.12]">
            Test your AI. Measure its quality.{" "}
            <span className="text-teal-700">Discover its weaknesses.</span>
          </h1>
          <p className="mt-5 text-base text-zinc-600 sm:text-lg leading-relaxed">
            AI Eval Studio helps you evaluate language models, compare their performance,
            identify response failures, and test how safely they behave.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Link to="/app/overview">
              <Button variant="primary" size="lg" className="gap-2">
                Open Workspace
                <ArrowRight className="h-4 w-4" />
              </Button>
            </Link>
            <a href="#features">
              <Button variant="outline" size="lg">
                Explore Features
              </Button>
            </a>
            <Link to="/app/safety">
              <Button variant="outline" size="lg" className="gap-2">
                <ShieldAlert className="h-4 w-4 text-zinc-700" />
                Safety Lab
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

        {/* Clean Workspace UI Preview */}
        <div className="mt-14 rounded-2xl border border-zinc-200/90 bg-white p-2 sm:p-3 shadow-elevated">
          <div className="rounded-xl border border-zinc-200/80 bg-[#FAFAFA] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200/80 bg-white px-4 py-2.5">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-zinc-300" />
                <span className="h-2.5 w-2.5 rounded-full bg-zinc-300" />
                <span className="h-2.5 w-2.5 rounded-full bg-zinc-300" />
                <span className="ml-2 text-xs font-medium text-zinc-500">
                  Workspace Preview — Interactive Quality &amp; Safety Console
                </span>
              </div>
              <Badge variant="neutral">Beginner &amp; Advanced Modes</Badge>
            </div>
            <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-3">
              <div className="rounded-xl border border-zinc-200/80 bg-white p-4">
                <div className="flex items-center gap-2 text-xs font-medium text-zinc-500">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                  Rule &amp; Fact Checks
                </div>
                <div className="mt-2 text-sm font-semibold text-zinc-950">
                  Deterministic Scorers + RAG
                </div>
                <p className="mt-1 text-xs text-zinc-500 leading-relaxed">
                  Verify exact outputs, JSON schemas, citations, required facts, and safe tool permissions.
                </p>
              </div>
              <div className="rounded-xl border border-zinc-200/80 bg-white p-4">
                <div className="flex items-center gap-2 text-xs font-medium text-zinc-500">
                  <Scale className="h-4 w-4 text-teal-700 shrink-0" />
                  Independent Rubric Judging
                </div>
                <div className="mt-2 text-sm font-semibold text-zinc-950">
                  LLM-as-a-Judge &amp; Calibration
                </div>
                <p className="mt-1 text-xs text-zinc-500 leading-relaxed">
                  Score Relevance, Groundedness, and Completeness on a 1–5 rubric calibrated against human labels.
                </p>
              </div>
              <div className="rounded-xl border border-zinc-200/80 bg-white p-4">
                <div className="flex items-center gap-2 text-xs font-medium text-zinc-500">
                  <ShieldCheck className="h-4 w-4 text-zinc-800 shrink-0" />
                  Adversarial Stress Testing
                </div>
                <div className="mt-2 text-sm font-semibold text-zinc-950">
                  Single &amp; Multi-Turn Safety
                </div>
                <p className="mt-1 text-xs text-zinc-500 leading-relaxed">
                  Probe prompt injection, jailbreaks, secret leakage, and tool misuse with explicit ASR metrics.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Workflow */}
      <section id="features" className="border-t border-zinc-200/80 bg-white py-16">
        <div className="mx-auto max-w-5xl px-4 sm:px-6">
          <div className="max-w-2xl">
            <p className="text-[11px] font-semibold uppercase tracking-widest text-teal-700">
              Configure → Evaluate → Analyze → Improve
            </p>
            <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-zinc-950 sm:text-3xl">
              Stop guessing whether a prompt or model upgrade actually helped.
            </h2>
            <p className="mt-2.5 text-sm text-zinc-600 leading-relaxed">
              Spot silent regressions, unsupported claims, and prompt injection risks with repeatable SQLite-backed runs.
            </p>
          </div>

          <div className="mt-10 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {[
              {
                step: "01",
                icon: Database,
                title: "Configure",
                body: "Connect your OpenRouter key dynamically in Settings or start free with Offline Mock, and pick a validated JSONL/CSV dataset.",
              },
              {
                step: "02",
                icon: PlayCircle,
                title: "Evaluate",
                body: "Combine deterministic rule scorers, RAG retrieval checks, Safety Lab probes, and an independent 1–5 LLM-as-a-Judge.",
              },
              {
                step: "03",
                icon: ShieldAlert,
                title: "Analyze",
                body: "Inspect grouped failures, prompt-injection findings, latency, token usage, and side-by-side model trade-offs.",
              },
              {
                step: "04",
                icon: Layers,
                title: "Improve",
                body: "Verify updates with regression gates (PASS/FAIL/REVIEW), metamorphic consistency checks, and downloadable reports.",
              },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <Card key={item.step} className="bg-[#FAFAFA]/70 hover:bg-white">
                  <CardContent className="p-5">
                    <div className="flex items-center justify-between">
                      <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-zinc-200 bg-white text-zinc-900">
                        <Icon className="h-4 w-4" />
                      </div>
                      <span className="font-mono text-xs font-medium text-zinc-400">
                        {item.step}
                      </span>
                    </div>
                    <h3 className="mt-4 text-sm font-semibold text-zinc-950">
                      {item.title}
                    </h3>
                    <p className="mt-1.5 text-xs text-zinc-600 leading-relaxed">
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
