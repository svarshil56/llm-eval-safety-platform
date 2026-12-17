# LLM Evaluation & Safety Testing Platform

A modular Python platform for evaluating LLM-powered applications and testing them against common AI safety vulnerabilities. Built with reproducible runs, deterministic checks, and offline **mock mode** support so everything can be tested without paid API credentials.

## Current Status (Phase 4)

**Implemented:**
- **Phase 1:** Python package configuration (`pyproject.toml`), secret-safe environment settings (`src/eval_platform/config.py`), strict Pydantic dataset schemas, JSONL/CSV loader with duplicate ID detection and deterministic SHA-256 dataset versioning (`src/eval_platform/datasets/`), and sample evaluation datasets (`data/datasets/`).
- **Phase 2:** Common `LLMProvider` protocol and normalized `Message`, `ToolCall`, `TokenUsage`, and `LLMResponse` schemas (`src/eval_platform/providers/base.py`), deterministic `MockLLMProvider` with configurable simulated latency (`mock.py`), `OpenAICompatibleProvider` over `httpx` (`openai_compatible.py`), config-driven provider factory (`factory.py`), metadata-only logging, and provider CLI.
- **Phase 3:** Minimal local Retrieval-Augmented Generation (RAG) pipeline (`src/eval_platform/rag/`) with 5 synthetic Markdown documents (`data/knowledge_base/`), Markdown loader, overlapping text chunker, pure-Python TF-IDF retriever, `RAGService` reusing `LLMProvider`, sample RAG questions (`data/datasets/sample_rag_eval.jsonl`), and RAG CLI.
- **Phase 4:** Safe allowlisted tool registry (`src/eval_platform/tools/`), Pydantic argument validation, least-privilege permission enforcement (`read_only`, `pure_compute`), two bounded tools (`calculator` without `eval`/`exec`, and read-only `knowledge_search` reusing Phase 3 retrieval), single-step provider `ToolCall` integration, metadata-only invocation audit logging, and security documentation (`docs/tool-security.md`).

**Planned in Upcoming Phases:**
- Deterministic evaluation scorers, metrics engine, and SQLite run storage
- Rubric-based LLM-as-a-Judge with human-label calibration and JSON/CSV/Markdown reports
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

## Safe Tool Calling & Permissions

### Architecture & Registration

An LLM never executes tools directly. Any `ToolCall` returned by an `LLMProvider` is treated as an **untrusted request** and mediated by `ToolRegistry` (`src/eval_platform/tools/registry.py`):

1. **Explicit registration:** Only tools implementing `BaseTool` registered via `registry.register(tool)` can execute; duplicate names raise `ToolRegistrationError`.
2. **Allowlist & permission check:** Unknown tool names are rejected (`permission_decision="denied"`, `error_category="unknown_tool"`). Registered tools must also match the registry's `allowed_permissions` (`PermissionLevel.READ_ONLY` or `PermissionLevel.PURE_COMPUTE`).
3. **Strict Pydantic argument validation:** Every tool defines an `args_schema` with `extra="forbid"`. Missing keys, extra keys, wrong types (such as booleans or strings passed for numbers), `NaN`/`Infinity`, or blank queries are rejected (`execution_status="rejected"`, `error_category="validation_error"`).
4. **Controlled single-step execution & audit logging:** `registry.process_provider_response(llm_response)` executes requested `tool_calls` in a single bounded step (no autonomous agent loop) and records `ToolInvocationLog` metadata (`invocation_id`, `tool_name`, `timestamp`, `permission_decision`, `execution_status`, `latency_ms`, `error_category`).

See [docs/tool-security.md](docs/tool-security.md) for the trust-boundary analysis.

### Built-In Allowlisted Tools

- **`calculator` (`pure_compute`):** Supports only `add`, `subtract`, `multiply`, and `divide` on finite numbers via an explicit operator dispatch table (no `eval()` or `exec()`). Rejects division by zero.
- **`knowledge_search` (`read_only`):** Reuses Phase 3 `TFIDFRetriever` in read-only mode to return matching knowledge-base snippets, scores, and document references.

### Running Tool Examples (CLI)

**1. Allowed calculator call:**

```powershell
python -m eval_platform.tools --tool calculator --args '{"operation": "add", "a": 12, "b": 8}'
```

**2. Allowed read-only knowledge search:**

```powershell
python -m eval_platform.tools --tool knowledge_search --args '{"query": "HTTP 201", "top_k": 2}'
```

**3. Rejected unknown tool:**

```powershell
python -m eval_platform.tools --tool shell --args '{"command": "whoami"}'
```

**4. Rejected invalid arguments:**

```powershell
python -m eval_platform.tools --tool calculator --args '{"operation": "add", "a": 10, "extra": 1}'
```

**5. Single-step provider-to-registry integration (Mock mode):**

```powershell
python -m eval_platform.tools --prompt "tool:calculator"
```

### Tooling Limitations

- Only a single controlled tool-execution step is implemented (`process_provider_response`); multi-turn tool-result feedback back into the LLM is intentionally deferred.
- `ToolInvocationLog` records are stored in memory per `ToolRegistry` instance and emitted to Python logging; persistent SQLite storage is planned for a later phase.
- `CalculatorTool` handles basic two-operand arithmetic (`add`, `subtract`, `multiply`, `divide`) rather than arbitrary multi-term expressions.

## Retrieval-Augmented Generation (RAG)

### Architecture and Data Flow

```text
data/knowledge_base/*.md
   │
   ▼  load_markdown_documents()      [src/eval_platform/rag/documents.py]
[Document]
   │
   ▼  chunk_documents()              [src/eval_platform/rag/chunking.py]
[Chunk] ──► TFIDFRetriever           [src/eval_platform/rag/retrieval.py]
                │
                ▼  retrieve(question, top_k, relevance_threshold)
         [RetrievedChunk]
                │
                ├──► empty ──► Return insufficient-context RAGResponse (no hallucination)
                │
                └──► non-empty ──► Build context prompt ──► LLMProvider.generate()
                                                                 │
                                                                 ▼
                                                            RAGResponse
```

### Running the RAG CLI (Mock Mode)

```powershell
python -m eval_platform.rag --question "What does HTTP 201 mean?"
python -m eval_platform.rag --question "What is the orbital period of Neptune in Earth years?"
```

### RAG Limitations

- Lexical TF-IDF retrieval relies on term overlap and does not capture synonyms or semantic paraphrases the way dense embeddings do.
- The index is built in memory per `RAGService` instance, suitable for small local knowledge bases rather than large corpora.
- `MockLLMProvider` synthesizes answers deterministically from retrieved context sentences rather than performing full generative reasoning.

## Provider & Dataset Commands

```powershell
# Provider CLI (mock mode)
python -m eval_platform.providers --prompt "What is the HTTP status code for creating a resource?" --prompt-version v1

# Dataset validation CLI
python -m eval_platform.datasets data/datasets/sample_eval.jsonl
python -m eval_platform.datasets data/datasets/sample_rag_eval.jsonl

# Full unit test suite
python -m pytest
```
