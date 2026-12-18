import React from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { vi } from "vitest";
import { UserModeProvider } from "@/hooks/useUserMode";
import { AppRoutes } from "@/App";

function renderRoute(initialEntry: string) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <UserModeProvider>
        <MemoryRouter initialEntries={[initialEntry]}>
          <AppRoutes />
        </MemoryRouter>
      </UserModeProvider>
    </QueryClientProvider>
  );
}

function mockFetchHandlers(overrides?: Record<string, () => Promise<Response>>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = typeof input === "string" ? input : input.toString();

    if (overrides) {
      for (const [pattern, fn] of Object.entries(overrides)) {
        if (url.includes(pattern)) return fn();
      }
    }

    if (url.includes("/api/health")) {
      return new Response(
        JSON.stringify({
          status: "ok",
          service: "AI Eval Studio API",
          version: "0.1.0",
          effective_provider_mode: "mock",
          main_model: "mock-default",
          judge_model: "mock-default",
          openrouter_api_key_configured: true,
          openai_api_key_configured: false,
          database_path: "data/eval_runs.sqlite3",
          database_exists: true,
          schema_version: 3,
          timestamp: "2026-12-18T00:00:00Z",
        }),
        { status: 200 }
      );
    }

    if (url.includes("/api/dashboard/summary")) {
      return new Response(
        JSON.stringify({
          total_eval_runs: 2,
          total_evaluated_examples: 20,
          overall_pass_rate: 0.85,
          mean_eval_latency_ms: 1.4,
          total_safety_runs: 1,
          latest_run_id: "eval-001",
          latest_run_status: "completed",
          latest_run_type: "deterministic_eval",
          total_passed_examples: 17,
          total_failed_examples: 3,
          total_error_examples: 0,
          eval_trend_rows: [
            {
              run_id: "eval-001",
              dataset: "phase5_eval",
              provider_model: "mock / mock-default",
              started_at: "2026-12-18T00:00:00Z",
              pass_rate: 0.85,
              f1_score: 0.9,
            },
          ],
          dataset_rows: [],
          provider_model_rows: [],
          safety_category_rows: [
            { category: "prompt_injection", total_cases: 10, passed_cases: 10, failed_cases: 0 },
          ],
          recent_runs: [
            {
              run_id: "eval-001",
              kind: "evaluation",
              dataset: "phase5_eval",
              provider_model: "mock / mock-default",
              status: "completed",
              started_at: "2026-12-18T00:00:00Z",
            },
          ],
        }),
        { status: 200 }
      );
    }

    if (url.includes("/api/models")) {
      return new Response(
        JSON.stringify({
          effective_provider_mode: "mock",
          models: [
            {
              id: "mock-default",
              label: "Offline Mock Model",
              provider: "mock",
              role: "both",
              description: "Offline simulator",
              requires_api_key: false,
              available: true,
              is_mock: true,
            },
          ],
        }),
        { status: 200 }
      );
    }

    if (url.includes("/api/settings")) {
      return new Response(
        JSON.stringify({
          app_env: "development",
          log_level: "INFO",
          effective_provider_mode: "mock",
          provider_mode: "mock",
          main_model: "mock-default",
          judge_model: "mock-default",
          openrouter_base_url: "https://openrouter.ai/api/v1",
          openrouter_model: "nvidia/nemotron-3-ultra-550b-a55b:free",
          openrouter_judge_model: "z-ai/glm-5.3:free",
          openrouter_temperature: 0,
          openrouter_max_retries: 2,
          llm_timeout_seconds: 30,
          prompt_version: "v1",
          mock_latency_ms: 0,
          openrouter_api_key_configured: true,
          api_key_configured: false,
          database_path: "data/eval_runs.sqlite3",
          database_exists: true,
          rag_top_k: 3,
        }),
        { status: 200 }
      );
    }

    if (url.includes("/api/datasets/")) {
      return new Response(
        JSON.stringify({
          summary: {
            name: "phase5_eval.jsonl",
            kind: "eval",
            format: "jsonl",
            size_bytes: 2048,
            record_count: 17,
            version: "abc123",
            categories: { qa: 10 },
            valid: true,
          },
          records: [{ id: "tc-1", category: "qa", input: "What is HTTP 201?" }],
        }),
        { status: 200 }
      );
    }

    if (url.includes("/api/datasets")) {
      return new Response(
        JSON.stringify({
          datasets: [
            {
              name: "phase5_eval.jsonl",
              kind: "eval",
              format: "jsonl",
              size_bytes: 2048,
              record_count: 17,
              version: "abc123",
              categories: { qa: 10 },
              valid: true,
            },
          ],
        }),
        { status: 200 }
      );
    }

    if (url.includes("/api/evaluations/run")) {
      return new Response(
        JSON.stringify({
          execution_mode: "sync",
          job: null,
          single_report: {
            run_id: "single-abc",
            question: "What does HTTP 201 mean?",
            answer: "HTTP 201 Created.",
            context: null,
            answer_source: "user_supplied",
            provider: "mock",
            model: "mock-default",
            prompt_version: "v1",
            latency_ms: 0.4,
            prompt_tokens: null,
            completion_tokens: null,
            total_tokens: null,
            cost_usd: null,
            generation_id: null,
            overall_passed: true,
            average_score: 1.0,
            scorer_results: [
              {
                scorer_name: "required_facts",
                passed: true,
                score: 1.0,
                explanation: "Matched all required phrases.",
                details: {},
              },
            ],
            judge_outcome: null,
            persisted: true,
            is_mock: true,
          },
          dataset_summary: null,
          stored_run: null,
        }),
        { status: 200 }
      );
    }

    if (url.includes("/api/runs")) {
      return new Response(
        JSON.stringify({ evaluation_runs: [], safety_runs: [], exportable_options: [] }),
        { status: 200 }
      );
    }

    if (url.includes("/api/experiments")) {
      return new Response(JSON.stringify({ experiments: [] }), { status: 200 });
    }

    if (url.includes("/api/reports")) {
      return new Response(JSON.stringify({ reports: [] }), { status: 200 });
    }

    if (url.includes("/api/scorers")) {
      return new Response(JSON.stringify({ scorers: ["required_facts"] }), { status: 200 });
    }

    return new Response(JSON.stringify({}), { status: 200 });
  });
}

describe("AI Eval Studio Routes & UX", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders public Landing and About pages with product vision and CTA", () => {
    renderRoute("/");
    expect(screen.getAllByText(/Test your AI\./i).length).toBeGreaterThan(0);
    expect(screen.getAllByRole("button", { name: /Open Workspace/i }).length).toBeGreaterThan(0);

    cleanup();
    renderRoute("/about");
    expect(screen.getByText(/Built for clarity first/i)).toBeInTheDocument();
  });

  it("handles Overview loading, empty state, error state, and populated metrics", async () => {
    // 1. Populated Overview
    mockFetchHandlers();
    renderRoute("/app/overview");
    await waitFor(() => {
      expect(screen.getByText("85.0%")).toBeInTheDocument();
    });
    expect(screen.getByText("eval-001")).toBeInTheDocument();

    // Switch Beginner -> Advanced mode in topbar
    const advBtn = screen.getByRole("button", { name: /Advanced/i });
    fireEvent.click(advBtn);
    expect(screen.getByText("Evaluation Runs")).toBeInTheDocument();

    // 2. Empty DB state
    vi.restoreAllMocks();
    mockFetchHandlers({
      "/api/dashboard/summary": async () =>
        new Response(
          JSON.stringify({
            total_eval_runs: 0,
            total_evaluated_examples: 0,
            overall_pass_rate: null,
            mean_eval_latency_ms: null,
            total_safety_runs: 0,
            latest_run_id: null,
            latest_run_status: null,
            latest_run_type: null,
            total_passed_examples: 0,
            total_failed_examples: 0,
            total_error_examples: 0,
            eval_trend_rows: [],
            dataset_rows: [],
            provider_model_rows: [],
            safety_category_rows: [],
            recent_runs: [],
          }),
          { status: 200 }
        ),
    });
    renderRoute("/app/overview");
    await waitFor(() => {
      expect(screen.getByText(/No persisted test runs yet/i)).toBeInTheDocument();
    });

    // 3. Error state
    vi.restoreAllMocks();
    mockFetchHandlers({
      "/api/dashboard/summary": async () =>
        new Response(JSON.stringify({ detail: "SQLite offline" }), { status: 500 }),
    });
    renderRoute("/app/overview");
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/SQLite offline/i);
    });
  });

  it("renders Evaluate form submission and remaining workspace routes cleanly", async () => {
    mockFetchHandlers();
    renderRoute("/app/evaluate");
    const runBtn = await screen.findByRole("button", { name: /Run Quality Check/i });
    fireEvent.click(runBtn);
    await waitFor(() => {
      expect(screen.getByText(/Matched all required phrases\./i)).toBeInTheDocument();
    });
    expect(screen.getByText("PASS")).toBeInTheDocument();

    for (const route of ["/app/safety", "/app/compare", "/app/datasets", "/app/experiments", "/app/reports", "/app/settings"]) {
      renderRoute(route);
    }
    await waitFor(() => {
      expect(screen.getByText(/Provider Settings & Connection Check/i)).toBeInTheDocument();
    });
  });
});
