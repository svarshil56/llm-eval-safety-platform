# AI Eval Studio — React + FastAPI Migration Plan

**Product Name:** AI Eval Studio
**Tagline:** Test your AI. Measure its quality. Discover its weaknesses.
**Target Stack:** React + Vite + TypeScript + Tailwind CSS + shadcn/ui + Lucide React + Recharts + React Router + TanStack Query (`frontend/`) backed by FastAPI + Pydantic (`backend/`) wrapping the existing Python evaluation engine (`src/eval_platform/`) and SQLite database (`data/eval_runs.sqlite3`).

---

## 1. Repository Audit Summary

### 1.1 Existing Entry Points & Modules
- **Legacy UI Entry Point (preserved during migration):**
  - `app/main.py` — Streamlit multipage UI (`Overview`, `Run Evaluation`, `LLM-as-a-Judge`, `AI Safety Testing`, `Experiments & History`, `Evaluation Intelligence`, `Reports`)
  - `app/services/` — Existing integration facades (`evaluation_service.py`, `judge_service.py`, `safety_service.py`, `experiment_service.py`, `report_service.py`, `intelligence_service.py`)
- **Core Python Engine (`src/eval_platform/`):**
  - `config.py` — `Settings` (`pydantic_settings`) reading `.env`, supporting `provider_mode` (`mock`, `openrouter`, `openai_compatible`), `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `OPENROUTER_JUDGE_MODEL`, `LLM_MOCK_MODE`, `LLM_PROVIDER`, `database_path`, and `safe_summary()` (never exposes secrets).
  - `datasets/` — `load_dataset()`, `compute_dataset_version()`, `Dataset`, `TestCase`, `Severity`, `DatasetValidationError` (strict JSONL/CSV validation + duplicate ID detection).
  - `providers/` — `LLMProvider` protocol, `MockLLMProvider`, `OpenAICompatibleProvider`, `OpenRouterProvider`, `create_provider()`, `create_judge_provider()`, plus `openrouter_test.py` live check CLI. Supports `sequence_probability` (when upstream `logprobs` are enabled), token usage, latency, generation ID, and cost (`None` when unavailable).
  - `rag/` — `load_markdown_documents()`, `chunk_documents()`, `TFIDFRetriever`, `RAGService` operating over `data/knowledge_base/*.md`.
  - `tools/` — Allowlisted `ToolRegistry`, `CalculatorTool`, `KnowledgeSearchTool`, Pydantic validation, permission checks, and `ToolInvocationLog`.
  - `evaluation/` — `EvaluationRunner`, `DefaultEvalApplication`, `build_default_scorers()`, 5 deterministic scorers (`ExactMatchScorer`, `RequiredFactsScorer`, `JsonSchemaScorer`, `CitationScorer`, `ToolUsageScorer`), `EvaluationRunSummary`, `CaseResult`.
  - `judge/` — `LLMJudge`, `MockJudge`, `create_judge()`, 1–5 rubric (`Relevance`, `Groundedness`, `Completeness`, nullable groundedness when no context, optional `confidence`), `run_calibration()` against `data/datasets/judge_calibration.jsonl`.
  - `metrics/` — `compute_confusion_matrix()`, `compute_classification_metrics()`, `compute_latency_stats()`, `build_metrics_report()`, `compare_benchmarks()`, JSON/CSV/Markdown report exporters.
  - `safety/` — `SafetyRunner`, `MultiTurnSafetyRunner`, `SafetyGuardrails`, `InputSafetyDetector`, `OutputSafetyDetector`, `load_adversarial_dataset()`, `load_multiturn_scenarios()`, synthetic secret redaction, ASR/Detection/FPR/FNR metrics.
  - `intelligence/` — `run_regression_analysis()` (PASS/FAIL/REVIEW paired case analysis), `analyze_failures()` + manual review persistence (`save_failure_review()`), `run_metamorphic_suite()` (transformations + structural consistency + optional judge entailment), `analyze_persisted_run_confidence()` & `analyze_confidence_dataset()` (Brier score, ECE, reliability buckets, explicit rejection of verbal confidence strings).
  - `storage/` — `SQLiteDatabase`, `StorageService`, idempotent v1–v3 schema migrations:
    - V1: `experiments`, `runs`, `evaluation_results`, `safety_runs`, `safety_results`, `reports`
    - V2: `failure_reviews`
    - V3: `metamorphic_runs`, `multiturn_safety_runs`

### 1.2 Verified Feature Matrix (Complete vs. Mocked vs. Missing)
| Capability | Implementation Status | Notes |
| --- | --- | --- |
| Providers (`MockLLMProvider`, `OpenAICompatibleProvider`, `OpenRouterProvider`) | Complete | Zero live calls in tests; real OpenRouter tested via opt-in `tests/live/test_openrouter_live.py` + `openrouter_test.py`. |
| Datasets (JSONL/CSV loader + SHA versioning) | Complete | Supports `data/datasets/*.jsonl`; upload endpoint needed in FastAPI for React UI. |
| Deterministic Evaluation + 5 Scorers + RAG | Complete | Propagates `sequence_probability` when `--logprobs` / `enable_logprobs=True` on supporting providers. |
| LLM-as-a-Judge & Human Calibration | Complete | Strict JSON validation, nullable groundedness, mock judge clearly distinguished from real judge. |
| AI Safety (Single-Turn & Multi-Turn) | Complete | Synthetic datasets (`safety_adversarial.jsonl`, `safety_multiturn.jsonl`), regex/heuristic detectors + guardrails. |
| Metrics & Benchmark Comparison | Complete | Confusion matrix, Precision/Recall/F1, Latency percentiles, fairness warnings. |
| Evaluation Intelligence Engine | Complete | Regression gates, failure taxonomy + reviews, metamorphic testing, confidence calibration. |
| SQLite Storage & Reporting (JSON/CSV/MD) | Complete | Schema v3 initialized in `data/eval_runs.sqlite3`. |
| FastAPI REST API (`backend/`) | **Not Yet Implemented** | To be built in Stages 2–3 over existing `src/eval_platform/` and `app/services/`. |
| React + Vite + Tailwind Frontend (`frontend/`) | **Not Yet Implemented** | To be built in Stages 4–8 replacing Streamlit UX while keeping `app/` intact. |

### 1.3 Baseline Test Suite
- Existing command: `.\.venv\Scripts\python.exe -m pytest -v`
- Current verified baseline: **115 passed, 1 skipped** (`tests/live/test_openrouter_live.py` skips unless `OPENROUTER_API_KEY` + opt-in env conditions are present).
- All existing unit tests MUST stay green throughout every stage.

---

## 2. Feature Mapping: Backend -> FastAPI -> React

| Existing Engine / Service | FastAPI Endpoint (`backend/app/`) | React Route (`frontend/`) | Beginner Mode | Advanced Mode |
| --- | --- | --- | --- | --- |
| `Settings.safe_summary()` & DB status | `GET /api/health`, `GET /api/settings` | `/app/settings`, Workspace status indicator | Clean readiness badge + guided setup | Resolved model IDs, DB path, timeout/retry status |
| Configured main & judge models | `GET /api/models` | `/app/evaluate`, `/app/settings` | Simple friendly labels + descriptions | Provider IDs, model slugs, judge vs main role |
| `OpenRouterProvider` / `create_provider()` connectivity | `POST /api/providers/test` | `/app/settings` | "Test Connection" button & clear status | Latency, HTTP/config error details, token usage |
| `load_overview_metrics()` (`experiment_service.py`) | `GET /api/dashboard/summary` | `/app/overview` | Plain-English KPIs, recent checks, quick start | F1 trends, latency breakdown, eval vs safety separation |
| `discover_dataset_files()`, `load_dataset()` | `GET /api/datasets`, `GET /api/datasets/{name}`, `POST /api/datasets` | `/app/datasets`, `/app/evaluate`, `/app/safety` | Guided file uploader + example dataset picker | Full record schema validation, SHA version hash, preview table |
| `run_interactive_evaluation()`, `run_dataset_evaluation()`, background jobs | `POST /api/evaluations/run`, `GET /api/evaluations/jobs/{job_id}`, `GET /api/evaluations/{run_id}` | `/app/evaluate` | Guided test form/dataset runner + pass/fail explanations | Individual scorer details, JSON schema checks, logprobs toggle, latency/cost |
| `evaluate_single_judge()`, `run_judge_calibration_suite()` | `POST /api/judgments/run`, `POST /api/judgments/calibrate`, `GET /api/judgments/rubric` | `/app/evaluate` (Judge tab / drawer) & `/app/compare` | 1–5 clarity bars + short summary | Dimension rationales, groundedness N/A status, MAE/calibration |
| `RAGService.answer_question()` | `POST /api/rag/evaluate` | `/app/evaluate` (RAG source option) | Answer + cited source cards | Retrieved chunk TF-IDF scores, snippet inspection |
| `run_safety_evaluation()`, `run_multiturn_safety_service()` | `POST /api/safety/run`, `POST /api/safety/multiturn/run`, `GET /api/safety/runs/{safety_run_id}` | `/app/safety` | Threat tests explained clearly, simple pass/blocked status | ASR, Detection Rate, FPR/FNR, regex findings, multi-turn trace |
| `create_tracked_experiment()`, `list_tracked_experiments()` | `GET /api/experiments`, `POST /api/experiments` | `/app/experiments` | Grouped project folders | Prompt version, scorer list, dataset/model bindings |
| `list_tracked_runs()`, `list_tracked_safety_runs()`, `get_run_with_results()` | `GET /api/runs`, `GET /api/runs/{run_id}` | `/app/experiments`, `/app/compare` | Filterable history table | Per-case outputs, error states, raw explanations |
| `compare_runs_by_id()`, `run_regression_service()` | `POST /api/compare`, `POST /api/intelligence/regression` | `/app/compare` | Side-by-side strengths & trade-offs | Precision/Recall/F1 deltas, compatibility warnings, gate thresholds |
| `analyze_failures_service()`, `update_failure_review_service()`, metamorphic & confidence | `GET /api/intelligence/failures`, `POST /api/intelligence/failures/review`, `POST /api/intelligence/metamorphic`, `GET /api/intelligence/confidence` | `/app/experiments` (Failure Inspector), `/app/evaluate` (Robustness) | Plain-English weakness grouping | Failure taxonomy review workflow, structural consistency, Brier/ECE |
| `export_reports_for_run()`, `list_stored_reports()`, `read_report_content()` | `GET /api/reports`, `POST /api/reports/export`, `GET /api/reports/{report_id}`, `GET /api/reports/{report_id}/download` | `/app/reports` | Clean summary report + 1-click download | JSON / CSV / Markdown raw preview + safety findings |
| Public Marketing & Explainer Views | Static (calls `GET /api/health` optional) | `/`, `/about` | Clear product story, workflow steps, live workspace CTA | Architecture & methodology overview |

---

## 3. Architecture & Migration Invariants

1. **Zero Duplicate Engine or Schema:** `backend/app/` imports and invokes `eval_platform.*` and `app.services.*` directly (or thin shared helpers referencing the exact same SQLite tables).
2. **Backend-Only Secrets:** `OPENROUTER_API_KEY` and `LLM_API_KEY` live exclusively in `.env` on the Python backend. Neither FastAPI schemas nor Vite (`VITE_*`) nor browser `localStorage` ever hold API keys.
3. **Honest Result Labeling:** Every response explicitly sets `is_mock: bool`, `provider`, `model`, and nullable telemetry (`prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`). Real provider failures return explicit HTTP errors (`400/401/402/429/502/504`)—never silent mock fallbacks.
4. **Background Job Tracking:** Multi-case evaluation and safety dataset runs can execute synchronously (for quick local/test runs or when `background=false`) OR asynchronously via FastAPI background tasks with `GET /api/evaluations/jobs/{job_id}` polling for smooth real-time progress without blocking timeouts.
5. **Streamlit Preserved:** Existing `app/` and `tests/unit/test_dashboard.py` remain fully functional until all 8 stages pass verification.

---

## 4. Staged Execution Roadmap

- **Stage 1:** Repository audit and `MIGRATION_PLAN.md` *(current stage)*.
- **Stage 2:** FastAPI scaffolding (`backend/app/`), dependencies (`pyproject.toml`), health, settings, models, and OpenRouter connection test endpoints + tests.
- **Stage 3:** Connect datasets, evaluations (+ background job runner), RAG, judge, safety (single + multi-turn), experiments, runs, compare/regression, intelligence, and reports endpoints + full FastAPI `TestClient` suite.
- **Stage 4:** Initialize `frontend/` (`React` + `Vite` + `TypeScript` + `Tailwind CSS` + `shadcn`-style clean SaaS components + `Lucide` + `Recharts` + `React Router` + `TanStack Query`), light-theme design system, global Beginner/Advanced mode context, and shell layout.
- **Stage 5:** Public Landing (`/`), About (`/about`), and Workspace Overview (`/app/overview`).
- **Stage 6:** Evaluate (`/app/evaluate` — deterministic, RAG, Judge, Metamorphic robustness) and AI Safety Testing (`/app/safety` — single-turn + multi-turn).
- **Stage 7:** Compare (`/app/compare`), Datasets (`/app/datasets` with JSONL/CSV upload), Experiments & Runs (`/app/experiments` with Failure Inspector), and Reports (`/app/reports`).
- **Stage 8:** Settings (`/app/settings`), frontend Vitest/React Testing Library suite + build check, security audit, README updates, and final verification.
