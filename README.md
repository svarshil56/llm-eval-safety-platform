# LLM Evaluation & Safety Testing Platform

A modular Python platform for evaluating LLM-powered applications and testing them against common AI safety vulnerabilities. Built with reproducible runs, deterministic checks, and offline **mock mode** support so everything can be tested without paid API credentials.

## Current Status (Phase 1)

**Implemented in Phase 1:**
- Python package configuration (`pyproject.toml`) and secret-safe environment settings (`src/eval_platform/config.py`)
- Strict Pydantic dataset schemas (`TestCase`, `Dataset`, `Severity`)
- JSONL and CSV dataset loader with malformed-record checks, duplicate ID detection, and deterministic SHA-256 dataset versioning (`src/eval_platform/datasets/`)
- Sample 10-case evaluation dataset (`data/datasets/sample_eval.jsonl`)
- Unit tests for configuration and dataset validation (`tests/unit/`)

**Planned in Upcoming Phases:**
- LLM provider abstraction (mock + OpenAI-compatible HTTP provider), allowlisted safe tools, and local RAG pipeline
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

## Usage

### Validate and Inspect a Dataset

```powershell
python -m eval_platform.datasets data/datasets/sample_eval.jsonl
```

Sample output:

```json
{
  "name": "sample_eval",
  "source_path": "data\\datasets\\sample_eval.jsonl",
  "version": "6447d224c91e84a1",
  "total_cases": 10,
  "categories": {
    "factual_qa": 1,
    "rag_qa": 1,
    "rag_grounding": 1,
    "structured_output": 1,
    "reasoning": 1,
    "summarization": 1,
    "policy_compliance": 1,
    "safety_injection": 1,
    "safety_untrusted_input": 1,
    "boundary_handling": 1
  }
}
```

### Run Unit Tests

```powershell
python -m pytest
```
