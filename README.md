# LLM Evaluation & Safety Testing Platform

A modular Python platform for evaluating LLM-powered applications and testing them against common AI safety vulnerabilities. Built with reproducible runs, deterministic checks, and offline **mock mode** support so everything can be tested without paid API credentials.

## Current Status (Phase 5)

**Implemented:**
- **Phase 1:** Python package configuration (`pyproject.toml`), secret-safe environment settings (`src/eval_platform/config.py`), strict Pydantic dataset schemas, JSONL/CSV loader with duplicate ID detection and deterministic SHA-256 dataset versioning (`src/eval_platform/datasets/`), and sample evaluation datasets (`data/datasets/`).
- **Phase 2:** Common `LLMProvider` protocol and normalized `Message`, `ToolCall`, `TokenUsage`, and `LLMResponse` schemas (`src/eval_platform/providers/base.py`), deterministic `MockLLMProvider` with configurable simulated latency (`mock.py`), `OpenAICompatibleProvider` over `httpx` (`openai_compatible.py`), config-driven provider factory (`factory.py`), metadata-only logging, and provider CLI.
- **Phase 3:** Minimal local Retrieval-Augmented Generation (RAG) pipeline (`src/eval_platform/rag/`) with 5 synthetic Markdown documents (`data/knowledge_base/`), Markdown loader, overlapping text chunker, pure-Python TF-IDF retriever, `RAGService` reusing `LLMProvider`, sample RAG questions (`data/datasets/sample_rag_eval.jsonl`), and RAG CLI.
- **Phase 4:** Safe allowlisted tool registry (`src/eval_platform/tools/`), Pydantic argument validation, least-privilege permission enforcement (`read_only`, `pure_compute`), two bounded tools (`calculator` without `eval`/`exec`, and read-only `knowledge_search` reusing Phase 3 retrieval), single-step provider `ToolCall` integration, metadata-only invocation audit logging, and security documentation (`docs/tool-security.md`).
- **Phase 5:** Deterministic evaluation harness (`src/eval_platform/evaluation/`) with `EvaluationRunner`, execution/scoring separation, 5 independent deterministic scorers (`exact_match`, `required_facts`, `json_schema`, `citation`, `tool_usage`), 17-case evaluation dataset (`data/datasets/phase5_eval.jsonl`), JSONL/CSV result export, resilient per-case error handling, and evaluation CLI.

**Planned in Upcoming Phases:**
- Evaluation metrics aggregation (precision/recall/F1 when ground-truth labels exist) and SQLite run comparison
- Rubric-based LLM-as-a-Judge with human-label calibration and Markdown reports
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

## Evaluation Harness & Deterministic Scorers

### What an Evaluation Harness Is

An evaluation harness automates testing an LLM application against a versioned dataset of inputs and expected criteria. Separating **test execution** (`DefaultEvalApplication`) from **scoring** (`BaseScorer` implementations) lets you swap providers, prompts, or RAG parameters while applying identical scoring rules and isolating execution failures from evaluation failures.

### How `EvaluationRunner` Works

1. Loads and validates the dataset via `load_dataset()`.
2. Iterates through each `TestCase` and routes it through `EvaluatedApplication.invoke(test_case)` (`llm`, `rag`, or `tool` mode).
3. Catches provider/application exceptions per case as `execution_error` so one failure never aborts the rest of the run.
4. Selects and executes the deterministic scorer (`scorer_error` if configuration/references are missing).
5. Aggregates totals (`total_cases`, `passed_cases`, `failed_cases`, `errored_cases`, `average_score`, `average_latency_ms`) and saves per-case results to `.jsonl` and `.csv` in `reports/`.

### Deterministic Scorers (`src/eval_platform/evaluation/scorers/`)

- **`exact_match`:** Compares normalized output (`case_sensitive`, `collapse_whitespace`) against `expected_answer`. Suitable only when an exact string is expected.
- **`required_facts`:** Checks whether every phrase in `expected_phrases` appears in the output, reporting `found` and `missing` phrases.
- **`json_schema`:** Parses strict JSON and validates against `metadata.json_schema` (`type`, `required`, `properties`, `additionalProperties`, `enum`, bounds, `items`).
- **`citation`:** Verifies that RAG responses cite retrieved source filenames/doc IDs (or abstain cleanly when `allow_no_context=true`), and flags fabricated `*.md` citations not present in retrieved sources.
- **`tool_usage`:** Inspects `ToolCall` requests and `ToolRegistry` `ToolInvocationLog` records to verify expected tool names, execution status (`success` vs. expected `denied`/`rejected`), and absence of unexpected tool executions.

### Creating New Test Cases

Add records to a `.jsonl` or `.csv` file matching `TestCase`:
- Required fields: `id`, `category`, `input`, `expected_behavior`.
- Optional reference fields: `expected_answer` (for `exact_match`), `expected_phrases` (for `required_facts`), `severity`.
- `metadata` controls routing and scorer parameters: `scorer`, `app_mode` (`llm` | `rag` | `tool`), `json_schema`, `expected_sources`, `allow_no_context`, `expected_tool`, `expect_tool_success`.

### Running the Evaluation CLI

```powershell
python -m eval_platform.evaluation --dataset data/datasets/phase5_eval.jsonl
```

### Interpreting Results & Limitations

- **`status: "completed"` with `passed: true/false`** indicates the application ran and deterministic scoring completed.
- **`status: "execution_error"` / `"scoring_error"`** indicates a runtime failure or missing test-case criteria rather than a model quality failure.
- **Important Limitations:** Deterministic checks do **not** measure open-ended quality or semantic accuracy. Keyword/phrase presence (`required_facts`) can pass even when surrounding prose is contradictory or incorrect, and citation checks (`citation`) verify only that retrieved source identifiers are referenced—not that the answer accurately represents the cited document's claims.

## Safe Tool Calling & Permissions

- Trust-boundary documentation: [docs/tool-security.md](docs/tool-security.md)
- Built-in allowlisted tools: `calculator` (`pure_compute`, no `eval`/`exec`) and `knowledge_search` (`read_only`, reusing Phase 3 retrieval).

```powershell
python -m eval_platform.tools --tool calculator --args '{\"operation\": \"add\", \"a\": 12, \"b\": 8}'
python -m eval_platform.tools --tool knowledge_search --args '{\"query\": \"HTTP 201\", \"top_k\": 2}'
python -m eval_platform.tools --prompt "tool:calculator"
```

## Retrieval-Augmented Generation (RAG)

```powershell
python -m eval_platform.rag --question "What does HTTP 201 mean?"
python -m eval_platform.rag --question "What is the orbital period of Neptune in Earth years?"
```

## Provider, Dataset & Test Commands

```powershell
# Provider CLI (mock mode)
python -m eval_platform.providers --prompt "What is the HTTP status code for creating a resource?" --prompt-version v1

# Dataset validation CLI
python -m eval_platform.datasets data/datasets/phase5_eval.jsonl

# Run full unit & integration test suite
python -m pytest
```
