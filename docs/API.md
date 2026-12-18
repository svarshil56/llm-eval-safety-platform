# AI Eval Studio — REST API Reference

Base URL (local dev): `http://127.0.0.1:8000` (OpenAPI interactive docs at `/docs`).
When `frontend` runs via Vite (`:5173`), `/api/*` requests proxy automatically to `:8000`.

## Error Envelope
All validation, provider, dataset, storage, and not-found errors return a consistent JSON structure:
```json
{
  "error": "provider_http_error",
  "detail": "OpenRouter HTTP 401: Invalid or missing OpenRouter API key",
  "status_code": 401,
  "request_path": "/api/providers/test"
}
```

---

## General
- `GET /api/health` — Backend readiness, active provider mode, generation & judge model names, SQLite existence, and schema version (`3`).
- `GET /api/settings` — Sanitized non-secret backend settings summary.
- `GET /api/dashboard/summary` — Aggregated overview KPIs, chronological eval trends, dataset/provider breakdowns, separate safety category counts, and recent runs.

## Dynamic Session Providers & Models
- `GET /api/providers/status` — Current session connection state (`connected`, `credential_source`, `masked_key`, `generation_model`, `judge_model`, `expires_at`).
- `POST /api/providers/connect` — Store API key in ephemeral server-side session (`HttpOnly` cookie), optionally verify with a live call, and set model defaults.
- `POST /api/providers/models/select` — Update session `generation_model` and `judge_model` independently.
- `POST /api/providers/disconnect` — Clear session credentials immediately and expire fallback for the session.
- `POST /api/providers/test` — Probe Mock, OpenRouter, or OpenAI-compatible connectivity without mock fallback.
- `GET /api/providers/models?refresh=false` (alias `GET /api/models`) — Dynamically fetch OpenRouter `/models` catalog metadata (context length, pricing, capabilities) plus offline mock simulator.

## Model Playground
- `POST /api/playground/generate` — Run an ad-hoc prompt against a selected model (`provider_mode`, `model_name`, `system_prompt`, `prompt`, `temperature`, `max_tokens`).
- `POST /api/playground/compare` — Compare two chosen models side-by-side on identical system and user prompts.

## Datasets
- `GET /api/datasets` — List and validate all JSONL/CSV files in `data/datasets/`.
- `GET /api/datasets/{dataset_name}?limit=50` — Inspect validation status, category counts, SHA version hash, and preview records.
- `POST /api/datasets?dataset_kind=eval|safety&overwrite=true` — Multipart `.jsonl`/`.csv` upload; validates schemas in staging before committing.
- `DELETE /api/datasets/{dataset_name}` — Delete user-uploaded dataset (built-in benchmark datasets return `403`).

## Evaluations, RAG & LLM-as-a-Judge
- `GET /api/scorers` — List registered deterministic scorers.
- `GET /api/evaluations` — List persisted evaluation runs.
- `POST /api/evaluations/run` — Execute `mode="single"` or `mode="dataset"` (set `background=true` to enqueue and poll). Supports `run_judge=true` + independent `judge_model_name`.
- `GET /api/evaluations/{run_id}` — Fetch stored run and per-case results.
- `GET /api/jobs/{job_id}` — Poll background job status (`queued | running | completed | failed`).
- `POST /api/judgments/run` — Run `MockJudge` or independent `LLMJudge` on one Q/A/context item.
- `GET /api/judgments/rubric` — Return the 1–5 scoring rubric specification.
- `POST /api/judgments/calibrate` — Calibrate judge scores against `judge_calibration.jsonl`.
- `POST /api/rag/evaluate` — Query local TF-IDF knowledge base + answer generation + optional judge groundedness & failure attribution.

## Safety Lab
- `POST /api/safety/run` — Run single-turn adversarial safety suite (sync or background).
- `GET /api/safety/runs/{safety_run_id}` — Fetch persisted safety run and probe-level results.
- `POST /api/safety/multiturn/run` — Run stateful multi-turn adversarial conversation scenarios.
- `GET /api/safety/multiturn/runs` — List persisted multi-turn safety runs.

## Experiments, Historical Runs, Comparison & Intelligence
- `GET /api/experiments` / `POST /api/experiments` / `GET /api/experiments/{experiment_id}`
- `GET /api/runs` / `GET /api/runs/{run_id}`
- `POST /api/compare` — Compare baseline vs. candidate persisted runs with optional PASS/FAIL/REVIEW regression gate.
- `POST /api/compare/models` — Execute one dataset across 2–4 model targets and report side-by-side metrics & trade-offs.
- `GET /api/intelligence/failures` / `POST /api/intelligence/failures/review`
- `POST /api/intelligence/metamorphic` / `GET /api/intelligence/metamorphic`
- `GET /api/intelligence/confidence`

## Reports
- `GET /api/reports` — List persisted JSON/CSV/Markdown report metadata.
- `POST /api/reports/export` — Generate JSON, CSV, and Markdown reports for any historical run.
- `GET /api/reports/{report_id}` — Return metadata and readable content.
- `GET /api/reports/{report_id}/download` — Stream downloadable report file.
