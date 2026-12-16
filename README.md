# LLM Evaluation & Safety Testing Platform

A modular Python platform for evaluating LLM-powered applications and testing them against common AI safety vulnerabilities. Built with reproducible runs, deterministic checks, and offline **mock mode** support so everything can be tested without paid API credentials.

## Current Status (Phase 2)

**Implemented:**
- **Phase 1:** Python package configuration (`pyproject.toml`), secret-safe environment settings (`src/eval_platform/config.py`), strict Pydantic dataset schemas, JSONL/CSV loader with duplicate ID detection and deterministic SHA-256 dataset versioning (`src/eval_platform/datasets/`), and 10-case sample dataset (`data/datasets/sample_eval.jsonl`).
- **Phase 2:** Common `LLMProvider` protocol and normalized `Message`, `ToolCall`, `TokenUsage`, and `LLMResponse` schemas (`src/eval_platform/providers/base.py`), deterministic `MockLLMProvider` with configurable simulated latency (`mock.py`), `OpenAICompatibleProvider` over `httpx` with timeout/HTTP/malformed-response handling (`openai_compatible.py`), config-driven provider factory (`factory.py`), metadata-only logging, and CLI entry point (`python -m eval_platform.providers`).

**Planned in Upcoming Phases:**
- Allowlisted safe tools, local RAG pipeline, deterministic evaluation scorers, metrics engine, and SQLite run storage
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

## Usage

### Run in Mock Mode (No API Key Required)

```powershell
python -m eval_platform.providers --prompt "What is the HTTP status code for creating a resource?"
```

Optional simulated latency and prompt version:

```powershell
$env:PROVIDER_MODE="mock"
$env:MOCK_LATENCY_MS="25"
python -m eval_platform.providers --prompt "What is the HTTP status code?" --prompt-version v1
```

### Run with an OpenAI-Compatible Provider

Set environment variables in your shell (or `.env`) without hardcoding keys in code:

```powershell
$env:PROVIDER_MODE="openai_compatible"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4o-mini"
$env:LLM_API_KEY="your-api-key-here"
$env:LLM_TIMEOUT_SECONDS="30.0"
python -m eval_platform.providers --prompt "Explain precision vs recall in one sentence." --prompt-version v1
```

### Validate and Inspect a Dataset

```powershell
python -m eval_platform.datasets data/datasets/sample_eval.jsonl
```

### Run Unit Tests

```powershell
python -m pytest
```
