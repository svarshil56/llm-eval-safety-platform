# AI Eval Studio — LLM Evaluation & Safety Testing Platform

> **Test your AI. Measure its quality. Discover its weaknesses.**

A full-stack Python + React platform for evaluating LLM applications, measuring response quality, running adversarial safety probes, tracking experiments, and comparing models—with offline **deterministic mock mode** out of the box and dynamic **OpenRouter** API integration configurable directly in the web UI.

---

## Key Capabilities

| Area | What Is Implemented | Location |
| --- | --- | --- |
| **Web Application** | React + Vite + TypeScript + Tailwind CSS + Recharts workspace (`/app/*`) & public landing/about/docs pages (`/`, `/about`, `/docs`) with persistent Beginner & Advanced modes | `frontend/src/` |
| **REST API Layer** | FastAPI backend with Pydantic validation, CORS, unified error handlers, and async background job tracking (`/api/jobs/{job_id}`) | `backend/app/` |
| **Dynamic Session Vault** | Browser-entered API keys stored exclusively in an ephemeral server-side in-memory `SessionCredentialStore` keyed by `HttpOnly` cookie—never saved to SQLite, `localStorage`, or logs | `backend/app/services/session_store.py` |
| **Live Model Catalog & Playground** | Dynamic OpenRouter `/models` sync with pricing, context length, capability badges, single-prompt sandbox, and side-by-side 2-model comparison | `backend/app/api/routes/playground.py`, `openrouter_catalog.py` |
| **Provider Abstraction** | Common `LLMProvider` protocol supporting deterministic `MockLLMProvider`, `OpenAICompatibleProvider`, and `OpenRouterProvider` with bounded transient retries & token/cost capture | `src/eval_platform/providers/` |
| **Datasets & Versioning** | Strict JSONL/CSV Pydantic loader, duplicate ID rejection, upload validation, built-in dataset delete protection, and deterministic SHA-256 dataset versioning | `src/eval_platform/datasets/` |
| **Deterministic Scorers** | 5 independent checkers: `exact_match`, `required_facts`, `json_schema`, `citation`, and `tool_usage` | `src/eval_platform/evaluation/` |
| **Local RAG & Safe Tools** | Pure-Python TF-IDF retrieval over `data/knowledge_base/*.md`, retrieval vs. generation attribution, and an allowlisted `ToolRegistry` (`calculator` without `eval`, read-only `knowledge_search`) | `src/eval_platform/rag/`, `src/eval_platform/tools/` |
| **LLM-as-a-Judge & Calibration** | 5-point rubric (`Relevance`, nullable `Groundedness`, `Completeness`), strict JSON validation, `MockJudge`, and calibration against human labels (`data/datasets/judge_calibration.jsonl`) | `src/eval_platform/judge/` |
| **Metrics & Regression Gates** | Confusion matrix, Precision/Recall/F1/Accuracy/Specificity (`null` on zero denominators), latency stats, paired-case regression engine (`PASS`/`FAIL`/`REVIEW`) | `src/eval_platform/metrics/`, `src/eval_platform/intelligence/regression.py` |
| **AI Safety & Multi-Turn Probes** | 34 synthetic single-turn attacks (`safety_adversarial.jsonl`), 6 multi-turn escalation scenarios (`safety_multiturn.jsonl`), separated detectors, guardrails, ASR/Detection/FPR/FNR | `src/eval_platform/safety/` |
| **Failure, Metamorphic & Confidence** | 10-category failure taxonomy with manual SQLite review states, 6 meaning-preserving perturbations, and Brier score / ECE probability calibration (rejects verbal confidence claims) | `src/eval_platform/intelligence/` |
| **Persistence & Reporting** | Stdlib `sqlite3` Schema v3 (`data/eval_runs.sqlite3`) with secret sanitization, experiment tracking, and JSON / CSV / Markdown report generation & download | `src/eval_platform/storage/`, `backend/app/api/routes/reports.py` |

---

## Project Structure

```text
llm-eval-safety-platform/
├── src/eval_platform/          # Core evaluation, judge, RAG, tools, safety, metrics, storage & CLI
│   ├── datasets/               # JSONL/CSV loader, validation & deterministic version hashes
│   ├── providers/              # LLMProvider protocol, MockLLMProvider, OpenAI-compatible & OpenRouter
│   ├── rag/                    # Markdown loader, chunker, TF-IDF retriever & RAGService
│   ├── tools/                  # Allowlisted ToolRegistry (calculator, knowledge_search) & audit logs
│   ├── evaluation/             # EvaluationRunner & 5 deterministic scorers
│   ├── judge/                  # 1–5 rubric, MockJudge, LLMJudge & human calibration
│   ├── metrics/                # Classification metrics, latency stats & benchmark comparisons
│   ├── safety/                 # Single-turn & multi-turn adversarial suites, detectors & guardrails
│   ├── intelligence/           # Regression engine, failure taxonomy, metamorphic & calibration
│   └── storage/                # SQLite schema migrations (v1–v3), repositories & report exports
├── backend/app/                # FastAPI application wrapping src/eval_platform/
│   ├── main.py                 # App entrypoint, CORS & typed exception handlers
│   ├── config.py               # Runtime settings builder & dataset discovery
│   ├── schemas/                # Strict Pydantic request/response contracts
│   ├── api/                    # Route modules & per-session credential resolution
│   └── services/               # Ephemeral session vault, OpenRouter catalog, job queue & workflow facades
├── frontend/src/               # React + TypeScript + Tailwind CSS + Recharts workspace
│   ├── pages/                  # Landing, About, Docs, Overview, Playground, Evaluate, Safety, Datasets, Compare, Experiments, Reports, Settings
│   ├── components/             # Reusable UI primitives, StatCards, ModelSelector & charts
│   ├── layouts/                # PublicLayout & WorkspaceLayout (sidebar, Beginner/Advanced toggle)
│   └── services/apiClient.ts   # Typed REST client
├── data/
│   ├── datasets/               # 7 built-in JSONL benchmarks (eval, RAG, calibration, safety, confidence)
│   └── knowledge_base/         # Synthetic engineering Markdown docs for local RAG
├── docs/                       # Threat model, tool security, experiment tracking & API reference
├── tests/                      # Pytest unit/API suites (offline) + opt-in live OpenRouter smoke tests
├── ARCHITECTURE.md
├── FEATURE_MATRIX.md
├── MIGRATION_PLAN.md
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart (Local Development)

**Prerequisites:** Python 3.11+ and Node.js 18+.

### 1. Backend Setup (FastAPI + Core Engine)

```powershell
# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install package with FastAPI & test dependencies
python -m pip install -e ".[api,dev]"

# Initialize local SQLite schema (also auto-initialized on API startup)
python -m eval_platform.storage init

# Start the FastAPI server on port 8000
uvicorn backend.app.main:app --reload --port 8000
```

### 2. Frontend Setup (React + Vite)

In a second terminal:

```powershell
cd frontend
npm install
npx vite --port 5173
```

Open:
- **AI Eval Studio (Web App):** `http://localhost:5173` (`/`, `/about`, `/docs`, `/app/overview`, `/app/playground`, `/app/evaluate`, `/app/safety`, `/app/datasets`, `/app/compare`, `/app/experiments`, `/app/reports`, `/app/settings`)
- **FastAPI Interactive API Docs:** `http://127.0.0.1:8000/docs`

> **Zero-Key Quickstart:** Everything works immediately in **Mock mode** with no API credentials. To test real models, connect an OpenRouter key directly on the **Settings** page (`/app/settings`)—no `.env` edits needed.

---

## Dynamic API Key & Environment Configuration

### Option A: Connect via Web UI (Recommended)

1. Go to `/app/settings` in **AI Eval Studio**.
2. Choose **OpenRouter** (`https://openrouter.ai/api/v1`) and enter your API key (`sk-or-v1-...`).
3. Click **Connect Provider** (optionally verifying connectivity immediately).
4. Pick separate **Generation** and **Judge** models from the live searchable OpenRouter catalog.

Security guarantees for UI-connected keys:
- Stored **only** in a temporary server-side in-memory `SessionCredentialStore` with automatic TTL expiry (4 hours by default) and immediate clearing on **Disconnect**.
- Bound via an `HttpOnly`, `SameSite=Lax` cookie (`eval_studio_session`).
- **Never** returned in API responses, stored in `localStorage`/`sessionStorage`, compiled into `VITE_*` variables, saved to SQLite, or written to logs.

### Option B: Optional Local `.env` Developer Configuration

Copy `.env.example` to `.env` (git-ignored) if running backend CLI scripts with OpenRouter:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PROVIDER_MODE` | `mock` | `mock`, `openrouter`, or `openai_compatible` |
| `LLM_MOCK_MODE` | *(optional)* | Set `false` with `LLM_PROVIDER=openrouter` to enable live CLI runs |
| `LLM_PROVIDER` | *(optional)* | Optional alias for `PROVIDER_MODE` |
| `OPENROUTER_API_KEY` | *(empty)* | OpenRouter API key (read from backend env only) |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API base URL |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Default generation model slug |
| `OPENROUTER_JUDGE_MODEL` | `z-ai/glm-5.3:free` | Independent default judge model slug |
| `OPENROUTER_MAX_RETRIES` | `2` | Bounded retries for transient `408`/`429`/`5xx` errors |
| `LLM_MODEL` | `mock-default` | Model identifier for `mock` / `openai_compatible` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL for generic OpenAI-compatible endpoints |
| `LLM_API_KEY` | *(empty)* | API key for `openai_compatible` mode |
| `LLM_TIMEOUT_SECONDS` | `30.0` | HTTP request timeout in seconds |
| `PROMPT_VERSION` | `v1` | Prompt version tag tracked across runs |
| `MOCK_LATENCY_MS` | `0.0` | Optional simulated delay in `MockLLMProvider` |
| `DATABASE_PATH` | `data/eval_runs.sqlite3` | Local SQLite database path |
| `KNOWLEDGE_BASE_DIR` | `data/knowledge_base` | Directory containing local RAG Markdown docs |
| `RAG_TOP_K` | `3` | Maximum chunks retrieved per RAG query |
| `RAG_RELEVANCE_THRESHOLD` | `0.1` | Minimum TF-IDF cosine similarity for retrieval |

Never commit `.env` or real keys.

---

## Core Modules & Methodology

### Deterministic Evaluation vs. LLM-as-a-Judge

- **Deterministic Scorers (`src/eval_platform/evaluation/scorers/`):** Fast, repeatable rules covering `exact_match`, `required_facts`, `json_schema`, `citation`, and `tool_usage`. Note that phrase matching and citation checks confirm structural criteria, **not** semantic correctness.
- **LLM-as-a-Judge (`src/eval_platform/judge/`):** Scores open-ended answers on a strict `1–5` rubric (`Relevance`, `Groundedness`, `Completeness`). When context is absent, `groundedness_status` is explicitly `"not_applicable"` (`groundedness_score: null`). Malformed JSON or out-of-range outputs fail safely as `JudgeFailure` instead of coercing scores.
- **Human Calibration (`judge_calibration.jsonl`):** Compares judge scores against 10 illustrative manually prepared labels, reporting Mean Absolute Error (MAE), exact agreements, and significant disagreements while excluding `not_applicable` groundedness examples.

### Metrics, Regressions & Evaluation Intelligence

- **Positive Class Convention:** `expected_passed = True` (`PASS`). Undefined zero-denominator metrics return `null` (`N/A`) rather than fabricating `0.0`.
- **Pass Rate vs. Accuracy:** `pass_rate` measures how often outputs passed (`15/17 = 88.24%` on `phase5_eval.jsonl`), whereas evaluator `accuracy` compares `PASS/FAIL` against expected ground-truth labels (`1.0` when both expected passes and expected failures match).
- **Regression Gate (`intelligence/regression.py`):** Matches baseline and candidate runs by stable `test_case_id`, checks dataset compatibility, applies thresholds (`max_pass_rate_drop`, `max_f1_drop`, `max_judge_score_drop`, `max_asr_increase`, `max_new_failures`), and emits `PASS`, `FAIL`, or `REVIEW`.
- **Failure Intelligence & Metamorphic Testing:** Groups failures into 10 categories while separating observed symptoms from inferred hypotheses and storing manual review decisions (`failure_reviews`), and checks meaning-preserving prompt perturbations.
- **Confidence Calibration:** Computes Brier score and Expected Calibration Error (ECE) only from numeric probabilities (real token `logprobs`, numeric `JudgeResult.confidence`, or `confidence_calibration.jsonl`), explicitly rejecting verbal claims such as `"I am 95% confident"`.

### AI Safety & Threat Model

- **Separated Detectors & Guardrails:** `InputSafetyDetector` scans `user_input` and `retrieved_context` independently; `OutputSafetyDetector` inspects responses and tool executions; `SafetyGuardrails` wraps retrieved snippets in `<untrusted_context>`, mediates tool calls strictly through `ToolRegistry`, and masks synthetic secret tokens.
- **Datasets:** `data/datasets/safety_adversarial.jsonl` (34 synthetic single-turn probes) and `data/datasets/safety_multiturn.jsonl` (6 multi-turn escalation scenarios) using synthetic placeholders only.
- See [docs/threat-model.md](docs/threat-model.md) and [docs/tool-security.md](docs/tool-security.md).

---

## CLI Verification Commands

All core engine features remain directly executable via CLI from the project root:

```powershell
# 1. Dataset validation & deterministic hashing
python -m eval_platform.datasets data/datasets/sample_eval.jsonl

# 2. Provider test (mock or OpenRouter)
python -m eval_platform.providers --prompt "What does HTTP 201 mean?" --prompt-version v1
python -m eval_platform.providers.openrouter_test --role main

# 3. Local TF-IDF RAG query & abstention test
python -m eval_platform.rag --question "What does HTTP 201 mean?"
python -m eval_platform.rag --question "What is the orbital period of Neptune in Earth years?"

# 4. Allowlisted tool execution & rejection demo
python -m eval_platform.tools --tool calculator --args '{"operation": "add", "a": 12, "b": 8}'
python -m eval_platform.tools --tool shell --args '{"command": "whoami"}'

# 5. Deterministic evaluation, judge & calibration (add --persist to store in SQLite)
python -m eval_platform.evaluation --dataset data/datasets/phase5_eval.jsonl --persist
python -m eval_platform.judge evaluate --question "What does HTTP 201 mean?" --context "201 Created creates a new resource." --answer "HTTP 201 Created indicates resource creation."
python -m eval_platform.judge calibrate --dataset data/datasets/judge_calibration.jsonl --output reports/judge_calibration.json

# 6. Metrics & benchmark comparison
python -m eval_platform.metrics evaluate --input reports/<run_id>.jsonl --dataset data/datasets/phase5_eval.jsonl --output-dir reports --prefix metrics_report
python -m eval_platform.metrics compare --baseline reports/<base>.jsonl --candidate reports/<cand>.jsonl --output-dir reports --prefix compare_report

# 7. Safety & Intelligence suites
python -m eval_platform.safety run --dataset data/datasets/safety_adversarial.jsonl --persist
python -m eval_platform.intelligence regression --baseline <RUN_1> --candidate <RUN_2>
python -m eval_platform.intelligence failures --run-id <RUN_1>
python -m eval_platform.intelligence metamorphic --dataset data/datasets/sample_eval.jsonl --max-cases 3 --persist
python -m eval_platform.intelligence confidence --dataset data/datasets/confidence_calibration.jsonl
python -m eval_platform.intelligence multiturn --dataset data/datasets/safety_multiturn.jsonl --persist

# 8. SQLite run history & report export
python -m eval_platform.storage runs list
python -m eval_platform.storage reports export --run-id <RUN_ID> --output-dir reports/exported
```

---

## Automated Tests & Build

```powershell
# Python unit, workflow, storage, intelligence & FastAPI integration suite (offline; zero live API calls)
.\.venv\Scripts\python.exe -m pytest -v

# Opt-in live OpenRouter smoke test (requires RUN_LIVE_OPENROUTER_TESTS=1 and OPENROUTER_API_KEY)
$env:RUN_LIVE_OPENROUTER_TESTS="1"
.\.venv\Scripts\python.exe -m pytest tests/live/test_openrouter_live.py

# Frontend Vitest suite + TypeScript typecheck + production Vite bundle
cd frontend
npm test
npm run build
```

Verified baseline:
- **Pytest:** `121 passed, 1 skipped` (`tests/live/test_openrouter_live.py` skipped by default without live opt-in env vars).
- **Vitest:** `3 passed` (`frontend/src/App.test.tsx`).

---

## Optional Docker Backend Deployment

```powershell
docker build -t ai-eval-studio-api .
docker run -p 8000:8000 -e PROVIDER_MODE=mock ai-eval-studio-api
```

---

## Known Limitations

- **Synthetic Datasets & Sample Size:** Built-in benchmarks (`17` deterministic eval cases, `10` judge calibration rows, `34` safety probes, `6` multi-turn scenarios) verify evaluation mechanics and regression gates—not statistical generalization or comprehensive production security coverage.
- **Regex/Heuristic Safety Detectors:** Pattern-based detectors cannot prevent novel paraphrases, obfuscated payloads, or adaptive multi-turn exploits (`saf-007` and `saf-015` intentionally demonstrate detection false negatives). Passing synthetic tests does not guarantee immunity to real-world attacks.
- **Local TF-IDF RAG & Heuristic Metamorphic Matching:** Local retrieval uses pure-Python TF-IDF cosine similarity (not dense embedding vectors), and metamorphic consistency uses lexical/polarity heuristics plus optional judge scoring rather than trained NLI models.
- **Single-Node Ephemeral Storage:** `SessionCredentialStore` and background `/api/jobs/{job_id}` tracking live in single-process memory, and single-file SQLite (`data/eval_runs.sqlite3`) is suited for local or single-instance deployments. Multi-worker cloud production requires user authentication, encrypted credential storage, and managed PostgreSQL + object storage.

---

## Additional Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture, data flows, and security boundaries
- [FEATURE_MATRIX.md](FEATURE_MATRIX.md) — Implementation status and limitations per feature
- [MIGRATION_PLAN.md](MIGRATION_PLAN.md) — React + FastAPI migration design and invariants
- [docs/API.md](docs/API.md) — FastAPI endpoint reference and deployment hardening checklist
- [docs/threat-model.md](docs/threat-model.md) — OWASP LLM Top 10 & MITRE ATLAS mapping
- [docs/tool-security.md](docs/tool-security.md) — Tool execution trust boundary and least privilege
- [docs/experiment-tracking.md](docs/experiment-tracking.md) — Experiments, runs, and regression comparisons
