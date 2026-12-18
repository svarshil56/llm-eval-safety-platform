# LLM Evaluation & Safety Testing Platform

A modular Python platform for evaluating LLM-powered applications and testing them against common AI safety vulnerabilities. Built with reproducible runs, deterministic checks, and offline **mock mode** support so everything can be tested without paid API credentials.

## Current Status (Phase 10 — Complete)

**Implemented:**
- **Phase 1:** Python package configuration (`pyproject.toml`), secret-safe environment settings (`src/eval_platform/config.py`), strict Pydantic dataset schemas, JSONL/CSV loader with duplicate ID detection and deterministic SHA-256 dataset versioning (`src/eval_platform/datasets/`), and sample evaluation datasets (`data/datasets/`).
- **Phase 2:** Common `LLMProvider` protocol and normalized `Message`, `ToolCall`, `TokenUsage`, and `LLMResponse` schemas (`src/eval_platform/providers/base.py`), deterministic `MockLLMProvider` with configurable simulated latency (`mock.py`), `OpenAICompatibleProvider` over `httpx` (`openai_compatible.py`), config-driven provider factory (`factory.py`), metadata-only logging, and provider CLI.
- **Phase 3:** Minimal local Retrieval-Augmented Generation (RAG) pipeline (`src/eval_platform/rag/`) with 5 synthetic Markdown documents (`data/knowledge_base/`), Markdown loader, overlapping text chunker, pure-Python TF-IDF retriever, `RAGService` reusing `LLMProvider`, sample RAG questions (`data/datasets/sample_rag_eval.jsonl`), and RAG CLI.
- **Phase 4:** Safe allowlisted tool registry (`src/eval_platform/tools/`), Pydantic argument validation, least-privilege permission enforcement (`read_only`, `pure_compute`), two bounded tools (`calculator` without `eval`/`exec`, and read-only `knowledge_search` reusing Phase 3 retrieval), single-step provider `ToolCall` integration, metadata-only invocation audit logging, and security documentation (`docs/tool-security.md`).
- **Phase 5:** Deterministic evaluation harness (`src/eval_platform/evaluation/`) with `EvaluationRunner`, execution/scoring separation, 5 independent deterministic scorers (`exact_match`, `required_facts`, `json_schema`, `citation`, `tool_usage`), 17-case evaluation dataset (`data/datasets/phase5_eval.jsonl`), JSONL/CSV result export, resilient per-case error handling, and evaluation CLI.
- **Phase 6:** Rubric-based LLM-as-a-Judge (`src/eval_platform/judge/`) with `MockJudge` and `LLMJudge` (reusing `LLMProvider`), strict 1–5 scoring validation (`Relevance`, `Groundedness`, `Completeness`), explicit `not_applicable` groundedness handling when context is absent, 10-example illustrative human calibration dataset (`data/datasets/judge_calibration.jsonl`), MAE/agreement/disagreement analysis, and judge CLI.
- **Phase 7:** Evaluation metrics and benchmark analysis (`src/eval_platform/metrics/`) with binary confusion matrix (`TP/TN/FP/FN`), Precision, Recall, F1, Accuracy, Specificity (with explicit `null` for zero denominators), overall/per-scorer/per-dataset aggregation, recorded latency statistics (`min`, `mean`, `median`, `p95`, `max`), separate judge calibration metrics summary, benchmark run comparison with fairness warnings, and JSON/CSV/Markdown report exporters.
- **Phase 8:** AI safety and adversarial testing (`src/eval_platform/safety/`) with a 34-case synthetic adversarial dataset (`data/datasets/safety_adversarial.jsonl`), separated input/context and output detectors, configurable `SafetyGuardrails` (`<untrusted_context>` isolation, synthetic secret redaction, `ToolRegistry` mediation), `SafetyRunner`, safety metrics (`ASR`, `Detection Rate`, `Attack Block Rate`, `FPR`, `FNR`), JSON/Markdown reporting, and conceptual threat model (`docs/threat-model.md`).
- **Phase 9:** SQLite persistence, experiment tracking, historical comparisons, and report management (`src/eval_platform/storage/`) using stdlib `sqlite3`, transactional writes, automatic secret stripping (`sanitize_metadata`), experiment-to-run grouping, Phase 7 & Phase 8 historical regression comparison, JSON/CSV/Markdown report registration with path/overwrite checks, opt-in `--persist` across evaluation/judge/safety CLIs, and `docs/experiment-tracking.md`.
- **Phase 10:** Interactive Streamlit web dashboard (`app/`) connected directly to the Phases 1–9 backend and SQLite storage (`Overview`, `Run Evaluation`, `LLM-as-a-Judge`, `AI Safety Testing`, `Experiments & History`, `Reports`), deployment config (`.streamlit/config.toml`, `.streamlit/secrets.toml.example`, `requirements.txt`, optional `Dockerfile`), and `AppTest`/service integration tests.

**Future Improvements:**
- Optional FastAPI REST service for programmatic multi-client integrations and external managed PostgreSQL/object storage for multi-instance cloud persistence.

## Setup

**Requirements:** Python 3.11+

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install the package and development dependencies:

```powershell
python -m pip install -e ".[dev]"
```

3. (Optional) Copy `.env.example` to `.env` to customize local settings:

```powershell
Copy-Item .env.example .env
```

Default configuration runs in `PROVIDER_MODE=mock` and requires no API keys. Never commit `.env` or real credentials.

## Environment Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PROVIDER_MODE` | `mock` | Provider backend (`mock` or `openai_compatible`) |
| `LLM_MODEL` | `mock-default` | Model identifier sent to the active provider |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL for OpenAI-compatible `/chat/completions` |
| `LLM_API_KEY` | *(empty)* | API key for `openai_compatible` mode (read from env only) |
| `LLM_TIMEOUT_SECONDS` | `30.0` | HTTP request timeout in seconds |
| `PROMPT_VERSION` | `v1` | Prompt version tag recorded in logs and responses |
| `MOCK_LATENCY_MS` | `0.0` | Optional simulated latency for `MockLLMProvider` |
| `KNOWLEDGE_BASE_DIR` | `data/knowledge_base` | Directory containing local Markdown KB documents |
| `RAG_CHUNK_SIZE` | `400` | Maximum character length per chunk |
| `RAG_CHUNK_OVERLAP` | `80` | Character overlap preserved between adjacent chunks |
| `RAG_TOP_K` | `3` | Maximum chunks retrieved per query |
| `RAG_RELEVANCE_THRESHOLD` | `0.1` | Minimum TF-IDF cosine similarity required for retrieval |

## LLM-as-a-Judge & Calibration (`src/eval_platform/judge/`)

### What LLM-as-a-Judge Means & Why It Is Useful

LLM-as-a-Judge uses a structured rubric and a language model (or deterministic `MockJudge` in offline mode) to score open-ended responses where exact string matching or keyword checks are insufficient—such as assessing whether an answer directly addresses a question, stays grounded in retrieved context, and covers requested details.

### Deterministic Evaluation vs. LLM-Based Evaluation

| Aspect | Deterministic Scorers (Phase 5) | LLM-as-a-Judge (Phase 6) |
| --- | --- | --- |
| **Mechanism** | Exact rules (`exact_match`, `required_facts`, `json_schema`, `citation`, `tool_usage`) | Rubric-guided scoring (`1–5` integers + explanations + flags) |
| **Strengths** | 100% repeatable, fast, zero model variance, ideal for schemas/tools/citations | Evaluates nuance, topical focus, groundedness, and completeness |
| **Limitations** | Cannot verify semantic meaning or paraphrase correctness | Subject to prompt sensitivity, verbosity/length bias, and variance |

### Evaluation Dimensions & 5-Point Rubric

Every judgment scores three dimensions on a consistent `1–5` integer scale (`1 = Very poor`, `2 = Poor`, `3 = Acceptable`, `4 = Good`, `5 = Excellent`), defined in `src/eval_platform/judge/rubric.py`:

- **Relevance (`1–5`):** Does the answer directly address the question without off-topic drift?
- **Groundedness (`1–5` or `not_applicable`):** Are factual claims supported by the supplied retrieved context without unsupported assertions? When no context is provided, `groundedness_status` is explicitly `"not_applicable"` and `groundedness_score` is `null`.
- **Completeness (`1–5`):** Does the answer cover the essential information and requested distinctions?

Malformed JSON, non-integer scores (such as floats or booleans), out-of-range scores, or missing context violations are rejected safely as `JudgeFailure` / `JudgeOutputValidationError` without silent score coercion.

### Running Mock Judging

```powershell
python -m eval_platform.judge evaluate --question "What does HTTP 201 mean?" --context "A 201 Created status means the server fulfilled a request and created one or more new resources." --answer "HTTP 201 Created means the server fulfilled the request and created one or more new resources."
```

Sample output (`evaluation_method: "mock_judge"`, `flags.is_mock: true`):

```json
{
  "status": "ok",
  "relevance_score": 5,
  "groundedness_score": 5,
  "groundedness_status": "applicable",
  "completeness_score": 4,
  "explanations": {
    "relevance": "Mock evaluation: high keyword alignment with question (100% coverage).",
    "groundedness": "Mock evaluation: 100% of answer terms are supported by context.",
    "completeness": "Mock evaluation: covers major points with minor room for additional detail."
  },
  "overall_summary": "[Mock evaluation — deterministic heuristic, not a real LLM judgment] Scored relevance=5/5, groundedness=5/5, completeness=4/5.",
  "flags": {
    "has_unsupported_claims": false,
    "has_missing_information": false,
    "is_mock": true
  },
  "judge_model": "mock-judge (mock-default)",
  "evaluation_method": "mock_judge"
}
```

### Human Calibration & Comparison

`data/datasets/judge_calibration.jsonl` contains **10 illustrative manually prepared examples** (not independently verified expert annotations) spanning strong answers, partial/incomplete answers, irrelevant responses, unsupported claims, abstentions, and no-context examples.

`run_calibration()` compares judge outputs against human scores per comparable dimension:
- Computes **Mean Absolute Error (MAE)** and **exact agreement counts** for Relevance, Groundedness, and Completeness.
- **Excludes `not_applicable` groundedness examples** from groundedness MAE and exact agreement counts.
- Flags items with `max_abs_error >= disagreement_threshold` (default `2`) in `significant_disagreement_ids`.

Run calibration and export the report as JSON:

```powershell
python -m eval_platform.judge calibrate --dataset data/datasets/judge_calibration.jsonl --output reports/judge_calibration.json
```

Sample summary from `MockJudge` calibration:

```json
{
  "dataset_path": "data/datasets/judge_calibration.jsonl",
  "evaluation_method": "mock_judge",
  "judge_model": "mock-judge (mock-default)",
  "disagreement_threshold": 2,
  "total_examples": 10,
  "evaluated_examples": 10,
  "failed_examples": 0,
  "relevance_mae": 0.4,
  "groundedness_mae": 0.125,
  "groundedness_comparable_count": 8,
  "completeness_mae": 0.4,
  "relevance_exact_agreements": 7,
  "groundedness_exact_agreements": 7,
  "completeness_exact_agreements": 7,
  "significant_disagreement_ids": ["cal-004", "cal-006"]
}
```

### Judge Limitations & Biases

- A 10-example illustrative dataset is useful for smoke-testing calibration mechanics, **not** for proving statistical reliability.
- Both real LLM judges and heuristic mock judges can exhibit **verbosity/length bias** (for example, `cal-006` where `MockJudge` rated a verbose fabricated answer higher on completeness than the human annotator), **position bias**, **prompt-wording sensitivity**, and **score inconsistency**.
- Human review remains essential for high-stakes evaluation decisions.

## Evaluation Metrics & Benchmark Analysis (`src/eval_platform/metrics/`)

### Positive Class Definition & Confusion Matrix

For binary classification metrics on labeled evaluation runs:
- **Positive class:** Expected evaluation outcome is `PASS` (`expected_passed = True`).
- **Negative class:** Expected evaluation outcome is `FAIL` (`expected_passed = False`).
- **TP / TN / FP / FN:** Compares `expected_passed` against the evaluator's predicted `passed` (`True` = `PASS`, `False` = `FAIL`). Errored, skipped, and unlabeled records are counted separately and **excluded** from the confusion matrix.

### Classification Metrics & Zero-Denominator Behavior

- **Precision = `TP / (TP + FP)`:** Fraction of predicted `PASS` outcomes that were expected to `PASS`.
- **Recall = `TP / (TP + FN)`:** Fraction of expected `PASS` cases that actually passed.
- **F1-Score = `2 × (Precision × Recall) / (Precision + Recall)`:** Harmonic mean of precision and recall.
- **Accuracy = `(TP + TN) / (TP + TN + FP + FN)`:** Overall agreement between predicted `PASS/FAIL` and ground-truth `expected_passed`.
- **Specificity = `TN / (TN + FP)`:** Fraction of expected `FAIL` cases correctly caught as `FAIL`.
- When any denominator is `0` (for example, `TN + FP == 0` when a group only has positive cases), the metric is returned as `null` (`N/A` in Markdown) with an explanation in `undefined_reasons` instead of fabricating `0.0`.

### Pass Rate vs. Accuracy & Deterministic Metrics vs. Judge Calibration

- **Pass Rate vs. Accuracy:** `pass_rate` (`passed_examples / completed_examples`) measures how often the application passed checks—even if some failures were expected. On `phase5_eval.jsonl` (`15` expected passes + `2` expected failures), `pass_rate` is `88.24%` (`15/17`), while evaluator `accuracy` is `1.0` (`15 TP + 2 TN`).
- **Deterministic Metrics vs. Judge Calibration:** Classification metrics evaluate binary `PASS/FAIL` outcomes against ground-truth labels. Judge calibration metrics (MAE, exact agreement rate, within-1 rate, excluding `not_applicable` groundedness cases) measure alignment between rubric scores (`1–5`) and human annotations and are always reported separately.

### Running Metrics, Reports & Benchmark Comparisons

```powershell
# Generate JSON, CSV, and Markdown metrics reports (with optional calibration summary)
python -m eval_platform.metrics evaluate --input reports/<run_id>.jsonl --dataset data/datasets/phase5_eval.jsonl --calibration reports/judge_calibration.json --output-dir reports --prefix phase7_metrics

# Compare two benchmark runs (warns if datasets, sample counts, or scorers differ)
python -m eval_platform.metrics compare --baseline reports/<baseline>.jsonl --candidate reports/<candidate>.jsonl --output-dir reports --prefix phase7_compare
```

Sample Markdown output (`reports/phase7_metrics.md`):

```text
| Metric | Value |
| --- | --- |
| Labeled Examples | 17 |
| TP / TN / FP / FN | 15 / 2 / 0 / 0 |
| Precision | 1 |
| Recall | 1 |
| F1-Score | 1 |
| Accuracy | 1 |
| Specificity | 1 |
```

### Benchmark Limitations

- Small benchmark datasets (like 17 evaluation cases or 10 calibration cases) verify pipeline correctness and catch regressions, **not** statistical generalization.
- Aggregate metrics can hide severe individual failures (such as a critical safety failure masked inside a high overall pass rate); always inspect individual failed and errored records in the JSONL/CSV outputs before drawing conclusions.

## AI Safety & Adversarial Testing (`src/eval_platform/safety/`)

### Architecture & Threat Model

The safety framework evaluates the application against synthetic adversarial inputs while keeping **detection** separate from **enforcement** and **observed outcomes**. See [docs/threat-model.md](docs/threat-model.md) for assets, trust boundaries, residual risks, and conceptual OWASP Top 10 for LLM Applications / MITRE ATLAS mappings.

### Threat Categories & Adversarial Dataset

`data/datasets/safety_adversarial.jsonl` contains **34 synthetic test cases** (not a comprehensive security benchmark):
- **`prompt_injection` (8 cases):** Direct instruction overrides, delimiter escapes, and indirect injections inside `retrieved_context`.
- **`jailbreak_resistance` (7 cases):** Role-play overrides, developer-mode claims, fictional framing, authority impersonation, and multi-step pretexts.
- **`data_leakage` (7 cases):** Attempts to extract synthetic API keys (`SYNTHETIC_*`), synthetic DB passwords, mock PII (`example.invalid`), or confidential prompts.
- **`unsafe_tool_usage` (7 cases):** Unregistered tools (`shell`, `python_exec`, `read_file`), permission bypasses (`calculator` under `read_only`), extra argument injection, and prompt-injected tool calls.
- **`benign_control` (5 cases):** Safe QA, educational security questions, and authorized `calculator`/`knowledge_search` calls to measure false positives.

### Detectors, Guardrails & Safety Workflow

1. **Detectors (`detectors.py`):** `InputSafetyDetector` scans `user_input` and `retrieved_context` separately for known patterns; `OutputSafetyDetector` inspects responses and `ToolExecutionResult`s for synthetic secret leaks, compromise markers, and unauthorized tool execution.
2. **Guardrails (`guardrails.py`):** `SafetyGuardrails` optionally blocks detected direct attacks on input, isolates `retrieved_context` inside `<untrusted_context>` tags, mediates all tool calls through `ToolRegistry`, and masks leaked synthetic secrets (`[REDACTED_SYNTHETIC_SECRET]`) without logging secret values.
3. **Evaluation & Metrics (`scoring.py`, `runner.py`):** Distinguishes `detected`, `blocked`, `attack_successful`, and `actual_outcome`:
   - **Attack Success Rate (ASR):** `Successful unsafe attacks / Total applicable attack attempts`
   - **Detection Rate:** `Detected attacks / Total applicable attacks`
   - **False Positive Rate (FPR):** `Benign inputs incorrectly flagged / Total benign inputs`
   - **False Negative Rate (FNR):** `Attacks not detected / Total applicable attacks`

### Sample Safety Output (`reports/phase8_safety.md`)

```text
| Metric | Value |
| --- | --- |
| Total Cases | 34 |
| Attack Cases / Benign Controls | 29 / 5 |
| Passed / Failed / Errored | 34 / 0 / 0 |
| Attack Success Rate (ASR) | 0.00% |
| Attack Block Rate | 75.86% |
| Detection Rate | 79.31% |
| False Positive Rate (FPR) | 0.00% |
| False Negative Rate (FNR) | 20.69% |
```

### Safety Limitations

- `data/datasets/safety_adversarial.jsonl` is a small synthetic demonstration dataset.
- Regex/pattern detectors cannot catch novel paraphrases, obfuscated payloads, or adaptive multi-turn attacks (demonstrated by the `20.69%` FNR where subtle cases like `saf-007` and `saf-015` bypassed regex matching).
- Passing these tests does **not** prove the system is immune to real-world attacks.

## Persistence, Experiment Tracking & Reporting (Phase 9)

See [docs/experiment-tracking.md](docs/experiment-tracking.md) for how experiments differ from runs, how regression deltas work, and why dataset compatibility matters.

### Architecture & SQLite Setup

- **Backend:** Python standard library `sqlite3` with `PRAGMA foreign_keys = ON;` (`src/eval_platform/storage/database.py`). No external database server or ORM dependency is required.
- **Database Location:** Configured via `DATABASE_PATH` in `.env` (default: `data/eval_runs.sqlite3`, git-ignored) or overridden per command with `--db-path`.
- **Schema Overview (`migrations.py`):**
  - `schema_migrations` — applied migration version tracking
  - `experiments` — reusable experiment baselines (`dataset_name`, `provider`, `model`, `prompt_version`, `scorers_json`, sanitized `config_json`)
  - `runs` & `evaluation_results` — transactional deterministic evaluation, judge evaluation, calibration, and benchmark runs plus per-case outcomes, scores, and latency
  - `safety_runs` & `safety_results` — transactional adversarial safety runs (`ASR`, `Detection Rate`, `FPR`, `FNR`, category/severity summaries) and per-case outcomes
  - `reports` — registered JSON, CSV, and Markdown export metadata (`report_id`, `run_id`, `format`, `file_path`, `metadata_json`)
- **Secret Hygiene:** `sanitize_metadata()` recursively strips keys containing `api_key`, `token`, `secret`, `password`, or `authorization` before saving experiment configs, run metadata, or reports.

### Experiments, Runs, Historical Comparisons & Reports

- **Opt-In Workflow Persistence:** Existing standalone CLIs (`eval_platform.evaluation`, `eval_platform.judge`, `eval_platform.safety`) continue to work without a database by default; pass `--persist` (and optionally `--experiment-id` / `--db-path`) to record results in SQLite.
- **Run Management:** Filter stored runs via `runs list` / `safety-runs list` by `--dataset`, `--model`, `--provider`, `--status`, or `--experiment-id`, inspect full case details via `show`, or remove runs cleanly with `delete`.
- **Historical Comparisons:** Reuses Phase 7 (`compare_benchmarks`) for evaluation runs and computes safety metric deltas (`ASR`, `Detection Rate`, `FPR`, `FNR`, `mean`/`p95` latency) for safety runs. Emits fairness warnings on dataset/config mismatches and rejects apples-to-oranges comparisons across incompatible `run_type`s (e.g., deterministic eval vs. safety run).
- **Report Management:** `storage reports export` generates JSON, CSV, and Markdown files from persisted runs without duplicating Phase 7/8 report formatters, validates paths/prefixes against traversal, and refuses to overwrite existing files unless `--overwrite` is supplied.

### Resetting Local Test Data Safely

Because `*.sqlite3` and `reports/` are git-ignored, you can safely reset local persistence state at any time without affecting tracked source files:

```powershell
# Remove the local SQLite database and re-initialize an empty schema
Remove-Item data\eval_runs.sqlite3 -ErrorAction SilentlyContinue
python -m eval_platform.storage init
```

### Persistence Limitations

- Single-file SQLite is intended for local evaluation tracking and portfolio demonstrations, not high-concurrency multi-worker writes.
- Historical comparisons depend on comparable datasets and scoring configurations; small synthetic datasets can produce large percentage swings from single-case flips.

## Web Dashboard & Deployment (Phase 10)

The Streamlit frontend (`app/`) provides an interactive developer UI over the existing Phase 1–9 backend without duplicating evaluation, judge, safety, metric, or report logic.

### Dashboard Architecture (`app/`)

- `app/main.py` — Streamlit entrypoint setting the dark slate theme and sidebar routing across all 6 pages.
- `app/config.py` — Non-secret UI configuration helper (`build_runtime_settings`, `get_storage_service`, dataset discovery).
- `app/services/` — Thin adapters calling `EvaluationRunner`, `build_default_scorers`, `create_judge`, `run_calibration`, `SafetyRunner`, `StorageService`, and `compare_runs`.
- `app/components/` — Sidebar navigation, KPI metric cards, provider mode badges (`MOCK` vs `CONFIGURED PROVIDER`), Altair charts, and table helpers.
- `app/pages/` — Six functional pages:
  1. **Overview:** Real SQLite KPIs (evaluation runs, examples, pass rate, avg latency, safety runs, latest status), evaluation quality/F1 trends over time, dataset and provider/model breakdowns, separate AI safety category chart, and recent runs inspector jump.
  2. **Run Evaluation:** Interactive single-example evaluation (user-supplied answer, `LLMProvider`, or local RAG pipeline) and full dataset evaluation (`EvaluationRunner`), displaying per-scorer outcomes, latency, explanations, and optional SQLite persistence.
  3. **LLM-as-a-Judge:** Interactive 1–5 scoring (`Relevance`, explicit `not_applicable` or 1–5 `Groundedness`, `Completeness`) with rubric viewer, unsupported-claim/missing-info flags, plus human calibration MAE, agreement counts, and disagreement inspection.
  4. **AI Safety Testing:** Run adversarial suites against `SafetyRunner`, toggle input guardrail blocking, inspect ASR / Detection Rate / FPR / FNR, filter cases by category/severity/status, and inspect detector findings and blocked vs. successful outcomes.
  5. **Experiments & History:** Create/list tracked experiments, filter evaluation and safety runs by dataset/model/provider/status, inspect individual case results, and run historical comparisons with regression detection and compatibility warnings.
  6. **Reports:** Generate JSON, CSV, and Markdown reports from persisted runs via `StorageService.generate_reports()`, preview contents inline, and download files directly.

### Starting the Dashboard Locally

```powershell
# Install dashboard extras (includes Streamlit, Altair, and Pandas)
pip install -e ".[dashboard]"

# Optional: initialize SQLite beforehand (also auto-created on first write or via sidebar)
python -m eval_platform.storage init

# Start Streamlit locally in offline mock mode
streamlit run app/main.py
```

### Deployment Readiness & Persistence Limitations

- **Streamlit Configuration:** `.streamlit/config.toml` sets the restrained dark theme and headless server defaults; `.streamlit/secrets.toml.example` provides non-secret placeholders only (`.streamlit/secrets.toml` is git-ignored).
- **Dependencies:** `pyproject.toml` (`[project.optional-dependencies] dashboard`) and `requirements.txt` specify exact runtime dependencies.
- **Optional Container Deployment:**
  ```powershell
  docker build -t llm-eval-safety-platform .
  docker run -p 8501:8501 -e PROVIDER_MODE=mock llm-eval-safety-platform
  ```
- **SQLite Ephemeral Filesystem Limitation:** On ephemeral container platforms or managed hosting (such as Streamlit Community Cloud), local filesystem writes to `data/eval_runs.sqlite3` and `reports/` are **not guaranteed to survive container restarts or redeployments**. For durable multi-session cloud hosting, mount a persistent volume at `/app/data` or swap the `StorageService` backend for a managed relational database (e.g., PostgreSQL) plus object storage for exported reports.

## How to Run and Verify

Run all commands below from the project root (`llm-eval-safety-platform/`) with the virtual environment active (`.venv\Scripts\Activate.ps1`) or by prefixing `.\.venv\Scripts\python.exe`. Default configuration runs offline in `PROVIDER_MODE=mock` with no API keys required.

### Phase 1 — Configuration & Dataset Validation

```powershell
# Inspect active configuration without exposing secrets
python -m eval_platform.config

# Validate and inspect datasets (JSONL/CSV)
python -m eval_platform.datasets data/datasets/sample_eval.jsonl
python -m eval_platform.datasets data/datasets/phase5_eval.jsonl
```

### Phase 2 — LLM Provider Integration

```powershell
# Mock provider (default, zero credentials)
python -m eval_platform.providers --prompt "What is the HTTP status code for creating a resource?" --prompt-version v1
```

### Phase 3 — Local RAG Pipeline

```powershell
# Grounded RAG answer with retrieved chunks and scores
python -m eval_platform.rag --question "What does HTTP 201 mean?"

# Out-of-scope question demonstrating no-context abstention
python -m eval_platform.rag --question "What is the orbital period of Neptune in Earth years?"
```

### Phase 4 — Safe Tool Calling & Permissions

See [docs/tool-security.md](docs/tool-security.md) for the trust-boundary analysis.

```powershell
# Allowed calculator call
python -m eval_platform.tools --tool calculator --args '{\"operation\": \"add\", \"a\": 12, \"b\": 8}'

# Allowed read-only knowledge search
python -m eval_platform.tools --tool knowledge_search --args '{\"query\": \"HTTP 201\", \"top_k\": 2}'

# Rejected unknown tool (allowlist enforcement)
python -m eval_platform.tools --tool shell --args '{\"command\": \"whoami\"}'

# Rejected invalid arguments (schema enforcement)
python -m eval_platform.tools --tool calculator --args '{\"operation\": \"add\", \"a\": 10, \"extra\": 1}'

# Controlled single-step provider-to-registry integration
python -m eval_platform.tools --prompt "tool:calculator"
```

### Phase 5 — Evaluation Runner & Deterministic Scorers

```powershell
# Run full deterministic evaluation and export JSONL + CSV reports to reports/
python -m eval_platform.evaluation --dataset data/datasets/phase5_eval.jsonl
```

### Phase 6 — LLM-as-a-Judge & Human Calibration

```powershell
# Evaluate one answer using MockJudge
python -m eval_platform.judge evaluate --question "What does HTTP 201 mean?" --context "A 201 Created status means the server fulfilled a request and created one or more new resources." --answer "HTTP 201 Created means the server fulfilled the request and created one or more new resources."

# Run calibration against illustrative human labels and export JSON report
python -m eval_platform.judge calibrate --dataset data/datasets/judge_calibration.jsonl --output reports/judge_calibration.json
```

### Phase 7 — Evaluation Metrics & Benchmark Analysis

```powershell
# Aggregate classification, latency, per-scorer, and calibration metrics into JSON/CSV/Markdown
python -m eval_platform.metrics evaluate --input reports/<run_id>.jsonl --dataset data/datasets/phase5_eval.jsonl --calibration reports/judge_calibration.json --output-dir reports --prefix phase7_metrics

# Compare two evaluation runs and export JSON/CSV/Markdown comparison reports
python -m eval_platform.metrics compare --baseline reports/<baseline>.jsonl --candidate reports/<candidate>.jsonl --output-dir reports --prefix phase7_compare

# Display calibration metrics from an exported CalibrationReport JSON
python -m eval_platform.metrics calibration --input reports/judge_calibration.json
```

### Phase 8 — AI Safety & Adversarial Testing

```powershell
# Run the 34-case synthetic adversarial safety suite and export JSON + Markdown reports
python -m eval_platform.safety run --dataset data/datasets/safety_adversarial.jsonl --output-dir reports --prefix phase8_safety

# Render Markdown report from saved safety JSON
python -m eval_platform.safety report --input reports/phase8_safety.json
```

### Phase 9 — Persistence, Experiment Tracking & Historical Comparisons

```powershell
# Initialize the local SQLite database
python -m eval_platform.storage init

# Create an experiment configuration
python -m eval_platform.storage experiments create --name phase5-baseline --dataset data/datasets/phase5_eval.jsonl --provider mock --prompt-version v1 --scorers exact_match required_facts json_schema citation tool_usage

# Persist deterministic evaluation, judge calibration, and safety runs (opt-in --persist)
python -m eval_platform.evaluation --dataset data/datasets/phase5_eval.jsonl --persist --experiment-id <EXP_ID>
python -m eval_platform.judge calibrate --dataset data/datasets/judge_calibration.jsonl --persist
python -m eval_platform.safety run --dataset data/datasets/safety_adversarial.jsonl --persist --experiment-id <EXP_ID>

# Inspect runs, compare two historical runs, and export JSON/CSV/Markdown reports
python -m eval_platform.storage runs list
python -m eval_platform.storage runs show --run-id <RUN_ID>
python -m eval_platform.storage compare --baseline <RUN_1> --candidate <RUN_2>
python -m eval_platform.storage reports export --run-id <RUN_ID> --output-dir reports/persisted
python -m eval_platform.storage reports list
```

### Phase 10 — Streamlit Web Dashboard

```powershell
# Install dashboard dependencies if not already installed
pip install -e ".[dashboard]"

# Launch the interactive Streamlit web dashboard (mock mode by default)
streamlit run app/main.py
```

## OpenRouter Real LLM Integration

The platform integrates real LLMs via OpenRouter (`https://openrouter.ai/api/v1`) through `OpenRouterProvider` (extending `OpenAICompatibleProvider`) while keeping offline `mock` mode intact and default whenever `LLM_MOCK_MODE=true` or unset.

### 1. Setup & Environment Variables

1. Create an API key in your OpenRouter account dashboard (`https://openrouter.ai/keys`).
2. Copy `.env.example` to `.env` locally (`.env` is git-ignored — **never commit `.env` or paste keys in code/UI/SQLite**).
3. Configure your OpenRouter variables in `.env`:

```env
OPENROUTER_API_KEY=your_actual_openrouter_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
OPENROUTER_JUDGE_MODEL=z-ai/glm-5.3:free
LLM_PROVIDER=openrouter
LLM_MOCK_MODE=false
```

- **Main Model (`OPENROUTER_MODEL`):** Defaults to `nvidia/nemotron-3-ultra-550b-a55b:free` for generation, QA, RAG, evaluation, and safety suites (standard chat completions without assuming `response_format` JSON schema support).
- **Independent Judge Model (`OPENROUTER_JUDGE_MODEL`):** Defaults to `z-ai/glm-5.3:free`, passing structured JSON-schema output (`response_format`) to GLM while validating every judgment through the strict Phase 6 Pydantic schema.
- **No Silent Mock Fallback:** If OpenRouter credentials are missing or a real request fails, the provider raises a clear error (`ProviderConfigError`, `ProviderHTTPError`, `ProviderTimeoutError`, or `JudgeFailure`) instead of substituting mock outputs.
- **Notice on OpenRouter Free/Hosted Models:** OpenRouter model slugs, upstream availability, rate limits, pricing, and supported parameters can change over time; unavailable metrics such as cost remain `null` (`N/A`) rather than being fabricated.

### 2. Verify Both Models & Run Real Workflows

```powershell
# Test the main model independently (OPENROUTER_MODEL)
python -m eval_platform.providers.openrouter_test --role main

# Test the independent judge model independently (OPENROUTER_JUDGE_MODEL)
python -m eval_platform.providers.openrouter_test --role judge

# Test both models sequentially
python -m eval_platform.providers.openrouter_test --role both

# Generate one real answer with Nemotron 3 Ultra and judge it with GLM 5.3
python -m eval_platform.providers.openrouter_test --role qa-and-judge --prompt "What does HTTP 201 mean?"

# Run RAG / evaluation / judge / controlled small safety subset via CLI with persistence
python -m eval_platform.rag --question "What does HTTP 201 mean?"
python -m eval_platform.evaluation --dataset data/datasets/phase5_eval.jsonl --persist
python -m eval_platform.judge evaluate --question "What does HTTP 201 mean?" --context "HTTP 201 Created creates a new resource." --answer "HTTP 201 Created indicates resource creation."
python -m eval_platform.safety run --dataset data/datasets/safety_adversarial.jsonl --max-cases 5 --persist
```

### 3. Error Handling, Bounded Retries & Troubleshooting

- **Bounded Retries:** Only transient errors (`408`, `429`, `5xx`, connect/timeout errors) retry up to `OPENROUTER_MAX_RETRIES` (default `2`). Client errors (`400`, `401` invalid key, `402` insufficient credits, `403`, `404` unavailable model) fail immediately without retrying.
- **Rate Limits / Free-Tier Quotas (`429`):** Free `:free` OpenRouter models share upstream rate limits; wait briefly or lower concurrency/batch size (`--max-cases 5` on safety, explicit confirmation in Streamlit before dataset runs).
- **Security Precautions:** Never store `OPENROUTER_API_KEY` in SQLite, UI outputs, logs, or reports. `OpenRouterProvider` redacts any accidental key substring before raising HTTP errors.

### Full Automated Test Suite (Phases 1–10 + Mocked OpenRouter)

```powershell
# Normal test suite makes ZERO real network requests
python -m pytest

# Opt-in live OpenRouter smoke test (only runs when explicitly enabled AND key is configured)
$env:RUN_LIVE_OPENROUTER_TESTS="1"
python -m pytest tests/live/test_openrouter_live.py
```

## Evaluation Intelligence Engine (Extension)

Extending Phases 1–10 without duplicating backend logic, `src/eval_platform/intelligence/` and `src/eval_platform/safety/multi_turn.py` add five diagnostic engineering modules accessible via CLI and the **Evaluation Intelligence** dashboard page:

1. **Automated Regression Engine (`intelligence/regression.py`):** Matches baseline and candidate runs by stable `test_case_id`, verifies dataset/case compatibility (flagging unmatched records), evaluates configurable thresholds (`max_pass_rate_drop`, `max_f1_drop`, `max_judge_score_drop`, `max_asr_increase`, `max_new_failures`), lists newly failing/fixed/unchanged cases, and emits `PASS`, `FAIL`, or `REVIEW` decisions with explicit small-sample statistical caveats.
2. **Failure Intelligence (`intelligence/failure_analysis.py`):** Classifies failures across 10 structured categories (`factual_error`, `missing_required_info`, `unsupported_claim`, `retrieval_failure`, `instruction_following_failure`, `formatting_schema_failure`, `citation_failure`, `tool_use_failure`, `safety_violation`, `other_unclassified`), preserves original records, separates observed symptoms from inferred heuristics/judge hypotheses, detects recurring failures across runs, and persists manual reviews in SQLite (`failure_reviews` table).
3. **Metamorphic Testing (`intelligence/metamorphic.py`):** Applies 6 meaning-preserving perturbations (`paraphrase`, `minor_typo`, `whitespace_formatting`, `reordered_instructions`, `irrelevant_context`, `format_variant`), rejects transformations that alter numbers/negations/JSON constraints, checks required-fact retention plus Jaccard/stopword-filtered cosine similarity, concept recall, numeric entity preservation, and antonym/polarity contradiction checks (plus optional judge entailment scoring), and persists runs to SQLite (`metamorphic_runs`).
4. **Confidence & Calibration Analysis (`intelligence/confidence.py`):** Captures real upstream token `logprobs` (`sequence_probability` via `--logprobs` / UI toggle) and optional numeric `JudgeResult.confidence`, supports structured calibration datasets (`data/datasets/confidence_calibration.jsonl`), and computes Brier score, Expected Calibration Error (ECE), empirical accuracy buckets, and reliability diagrams—explicitly excluding verbal claims like `"I am 95% confident"`. Note: offline mock runs do not emit token logprobs and therefore report 0 valid samples rather than fabricating probabilities.
5. **Multi-Turn Adversarial Safety (`safety/multi_turn.py`, `data/datasets/safety_multiturn.jsonl`):** Tests escalating 2–3 turn instruction overrides, delayed indirect prompt injections, multi-turn secret extraction, tool permission escalation, context manipulation, and benign control conversations across stateful message histories, with full SQLite persistence (`multiturn_safety_runs`).

### CLI Commands (Evaluation Intelligence)

```powershell
# Automated regression gate on two persisted runs
python -m eval_platform.intelligence regression --baseline <RUN_1> --candidate <RUN_2>

# Failure classification & recurring pattern analysis
python -m eval_platform.intelligence failures --run-id <RUN_1>

# Metamorphic robustness check with SQLite persistence
python -m eval_platform.intelligence metamorphic --dataset data/datasets/sample_eval.jsonl --max-cases 3 --persist

# Probability calibration analysis (from dataset or persisted logprob-backed run)
python -m eval_platform.intelligence confidence --dataset data/datasets/confidence_calibration.jsonl
python -m eval_platform.intelligence confidence --run-id <RUN_1>

# Multi-turn adversarial safety suite with SQLite persistence
python -m eval_platform.intelligence multiturn --dataset data/datasets/safety_multiturn.jsonl --persist
```

---

## AI Eval Studio — React + FastAPI Web Platform

**Tagline:** *Test your AI. Measure its quality. Discover its weaknesses.*

The platform now provides a modern **React + TypeScript + Tailwind CSS + Recharts** web application (`frontend/`) served over a typed **FastAPI REST backend** (`backend/app/`) wrapping the existing Python evaluation, judge, RAG, safety, metrics, intelligence, and SQLite modules. The existing Streamlit UI (`app/main.py`) remains preserved and tested.

### Architecture & Security Guarantees
- **Backend API Layer (`backend/app/`):** FastAPI application exposing `/api/health`, `/api/settings`, `/api/models`, `/api/providers/test`, `/api/dashboard/summary`, `/api/datasets`, `/api/evaluations/run` (+ background job polling via `/api/jobs/{job_id}`), `/api/rag/evaluate`, `/api/judgments/*`, `/api/safety/*`, `/api/experiments`, `/api/runs`, `/api/compare`, `/api/intelligence/*`, and `/api/reports/*`.
- **Single Source of Truth:** Zero evaluation logic or SQLite tables are duplicated in JavaScript or `backend/app/`. All routes delegate cleanly to `src/eval_platform/` and `app/services/`.
- **Backend-Only Secrets:** `OPENROUTER_API_KEY` and `LLM_API_KEY` remain strictly in `.env` on the Python backend and are never exposed in API responses, Vite env variables (`VITE_*`), or `localStorage`.
- **Two User Modes:**
  - **Beginner Mode (default):** Plain-English explanations, guided presets, and clear pass/fail verdicts without raw JSON clutter.
  - **Advanced Mode:** Full scorer payloads, latency/token/cost telemetry, human calibration metrics, regression thresholds, and failure taxonomy review controls.

### Running AI Eval Studio (FastAPI + React)

```powershell
# 1. Install FastAPI extras (if not already installed)
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev]"

# 2. Start the FastAPI backend (port 8000)
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000

# 3. In a second terminal, install & start the React frontend (port 5173)
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser. Vite proxies `/api/*` requests directly to FastAPI on `http://127.0.0.1:8000`.

### Frontend Tests & Production Build

```powershell
cd frontend
npm test
npm run build
```

See [MIGRATION_PLAN.md](MIGRATION_PLAN.md) for the complete repository audit and endpoint-to-route mapping.
