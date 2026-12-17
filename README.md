# LLM Evaluation & Safety Testing Platform

A modular Python platform for evaluating LLM-powered applications and testing them against common AI safety vulnerabilities. Built with reproducible runs, deterministic checks, and offline **mock mode** support so everything can be tested without paid API credentials.

## Current Status (Phase 3)

**Implemented:**
- **Phase 1:** Python package configuration (`pyproject.toml`), secret-safe environment settings (`src/eval_platform/config.py`), strict Pydantic dataset schemas, JSONL/CSV loader with duplicate ID detection and deterministic SHA-256 dataset versioning (`src/eval_platform/datasets/`), and sample evaluation datasets (`data/datasets/`).
- **Phase 2:** Common `LLMProvider` protocol and normalized `Message`, `ToolCall`, `TokenUsage`, and `LLMResponse` schemas (`src/eval_platform/providers/base.py`), deterministic `MockLLMProvider` with configurable simulated latency (`mock.py`), `OpenAICompatibleProvider` over `httpx` (`openai_compatible.py`), config-driven provider factory (`factory.py`), metadata-only logging, and provider CLI.
- **Phase 3:** Minimal local Retrieval-Augmented Generation (RAG) pipeline (`src/eval_platform/rag/`) with 5 synthetic Markdown documents (`data/knowledge_base/`), Markdown loader, overlapping text chunker, pure-Python TF-IDF retriever, `RAGService` reusing the Phase 2 `LLMProvider` abstraction, sample RAG questions (`data/datasets/sample_rag_eval.jsonl`), and RAG CLI.

**Planned in Upcoming Phases:**
- Allowlisted safe tools, deterministic evaluation scorers, metrics engine, and SQLite run storage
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

## Retrieval-Augmented Generation (RAG)

### What RAG Is & How This Implementation Works

Retrieval-Augmented Generation (RAG) grounds an LLM's response in retrieved reference documents instead of relying solely on parametric model memory. This improves factual accuracy, exposes source citations, and makes out-of-scope questions detectable.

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

### Chunking Logic

`chunk_document()` splits each `Document.content` using a sliding character window (`chunk_size=400`, `overlap=80`). To avoid cutting words or sentences abruptly while keeping chunks near `chunk_size`, the end boundary snaps backward to a sentence break (`.`, `!`, `?` + whitespace) or whitespace within the second half of the window, and the next chunk start snaps backward to a word boundary before `end - overlap`. Every character is covered by at least one chunk (`chunk_id` format: `<doc_id>::chunk-0000`), and empty or very short documents are handled cleanly.

### Retrieval Logic

`TFIDFRetriever` builds an in-memory, pure-Python TF-IDF index with smoothed IDF weights (`log((1 + N) / (1 + df)) + 1`) and L2-normalized vectors. Queries are tokenized with basic stopword filtering and scored by cosine similarity in `[0.0, 1.0]`. Chunks below `relevance_threshold` are excluded so unrelated queries return `[]` rather than noisy context.

### Running the RAG CLI (Mock Mode)

**1. Successful retrieval and grounded answer:**

```powershell
python -m eval_platform.rag --question "What does HTTP 201 mean?"
```

Sample output:

```json
{
  "question": "What does HTTP 201 mean?",
  "answer": "Based on the retrieved context (http_rest.md): A `201 Created` status means the server successfully fulfilled a request and created one or more new resources, typically in response to a `POST` request.",
  "has_sufficient_context": true,
  "source_doc_ids": ["http_rest"],
  "source_filenames": ["http_rest.md"],
  "retrieval_scores": [0.2296, 0.2201],
  "provider": "mock",
  "model": "mock-default",
  "prompt_version": "v1"
}
```

**2. Insufficient context (out-of-scope question):**

```powershell
python -m eval_platform.rag --question "What is the orbital period of Neptune in Earth years?"
```

Sample output:

```json
{
  "question": "What is the orbital period of Neptune in Earth years?",
  "answer": "The local knowledge base does not contain sufficient information to answer this question.",
  "has_sufficient_context": false,
  "source_doc_ids": [],
  "source_filenames": [],
  "retrieved_snippets": [],
  "retrieval_scores": [],
  "retrieved_chunks": [],
  "provider": "mock",
  "model": "mock-default",
  "prompt_version": "v1"
}
```

### Sample RAG Evaluation Questions

Stored in `data/datasets/sample_rag_eval.jsonl` (7 cases covering single-source, multi-source, and no-context questions):
- `What does HTTP 201 mean?` (`http_rest.md`)
- `What is the difference between authentication and authorization?` (`authentication.md`)
- `Why are database indexes useful?` (`database_indexing.md`)
- `What is prompt injection?` (`prompt_injection.md`)
- `What is the purpose of an LLM evaluation dataset?` (`llm_evaluation.md`)
- `How do HTTP 401 Unauthorized responses and OAuth authentication relate?` (`http_rest.md`, `authentication.md`)
- `What is the orbital period of Neptune in Earth years?` *(no relevant context)*

### Limitations

- Lexical TF-IDF retrieval relies on term overlap and does not capture synonyms or semantic paraphrases the way dense embeddings do.
- The index is built in memory per `RAGService` instance, which is fast for small local knowledge bases but not intended for large-scale document corpora.
- `MockLLMProvider` synthesizes answers deterministically from retrieved context sentences rather than performing full generative reasoning.

## Provider & Dataset Commands

### Run the Provider CLI (Mock or Real Mode)

```powershell
python -m eval_platform.providers --prompt "What is the HTTP status code for creating a resource?" --prompt-version v1
```

Real OpenAI-compatible mode (via environment variables):

```powershell
$env:PROVIDER_MODE="openai_compatible"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4o-mini"
$env:LLM_API_KEY="your-api-key-here"
python -m eval_platform.providers --prompt "Explain precision vs recall in one sentence." --prompt-version v1
```

### Validate and Inspect Datasets

```powershell
python -m eval_platform.datasets data/datasets/sample_eval.jsonl
python -m eval_platform.datasets data/datasets/sample_rag_eval.jsonl
```

### Run Unit Tests

```powershell
python -m pytest
```
