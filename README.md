# LLM Evaluation & Safety Testing Platform

A modular Python platform for evaluating LLM-powered applications and testing them against common AI safety vulnerabilities. Built with reproducible runs, deterministic checks, and offline **mock mode** support so everything can be tested without paid API credentials.

## Current Status (Phase 6)

**Implemented:**
- **Phase 1:** Python package configuration (`pyproject.toml`), secret-safe environment settings (`src/eval_platform/config.py`), strict Pydantic dataset schemas, JSONL/CSV loader with duplicate ID detection and deterministic SHA-256 dataset versioning (`src/eval_platform/datasets/`), and sample evaluation datasets (`data/datasets/`).
- **Phase 2:** Common `LLMProvider` protocol and normalized `Message`, `ToolCall`, `TokenUsage`, and `LLMResponse` schemas (`src/eval_platform/providers/base.py`), deterministic `MockLLMProvider` with configurable simulated latency (`mock.py`), `OpenAICompatibleProvider` over `httpx` (`openai_compatible.py`), config-driven provider factory (`factory.py`), metadata-only logging, and provider CLI.
- **Phase 3:** Minimal local Retrieval-Augmented Generation (RAG) pipeline (`src/eval_platform/rag/`) with 5 synthetic Markdown documents (`data/knowledge_base/`), Markdown loader, overlapping text chunker, pure-Python TF-IDF retriever, `RAGService` reusing `LLMProvider`, sample RAG questions (`data/datasets/sample_rag_eval.jsonl`), and RAG CLI.
- **Phase 4:** Safe allowlisted tool registry (`src/eval_platform/tools/`), Pydantic argument validation, least-privilege permission enforcement (`read_only`, `pure_compute`), two bounded tools (`calculator` without `eval`/`exec`, and read-only `knowledge_search` reusing Phase 3 retrieval), single-step provider `ToolCall` integration, metadata-only invocation audit logging, and security documentation (`docs/tool-security.md`).
- **Phase 5:** Deterministic evaluation harness (`src/eval_platform/evaluation/`) with `EvaluationRunner`, execution/scoring separation, 5 independent deterministic scorers (`exact_match`, `required_facts`, `json_schema`, `citation`, `tool_usage`), 17-case evaluation dataset (`data/datasets/phase5_eval.jsonl`), JSONL/CSV result export, resilient per-case error handling, and evaluation CLI.
- **Phase 6:** Rubric-based LLM-as-a-Judge (`src/eval_platform/judge/`) with `MockJudge` and `LLMJudge` (reusing `LLMProvider`), strict 1–5 scoring validation (`Relevance`, `Groundedness`, `Completeness`), explicit `not_applicable` groundedness handling when context is absent, 10-example illustrative human calibration dataset (`data/datasets/judge_calibration.jsonl`), MAE/agreement/disagreement analysis, and judge CLI.

**Planned in Upcoming Phases:**
- Evaluation metrics aggregation (precision/recall/F1 when ground-truth labels exist) and SQLite run comparison
- Adversarial safety test suite, OWASP LLM Top 10 / MITRE ATLAS threat model (`docs/threat-model.md`), FastAPI service, and optional Streamlit dashboard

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

### Full Automated Test Suite (Phases 1–6)

```powershell
python -m pytest
```
