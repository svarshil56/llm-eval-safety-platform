# AI Eval Studio — Feature Matrix

Verified feature audit across the Python evaluation engine, FastAPI API layer, React frontend, and SQLite storage.

| Area | Feature | Status | Implementation Location | Honest Notes / Limitations |
| --- | --- | --- | --- | --- |
| **Provider Integration** | Offline Deterministic Mock Mode | **Implemented** | `src/eval_platform/providers/mock.py` | Zero network calls; emits zero token/cost/logprobs telemetry (`null`). |
| | OpenRouter & OpenAI-Compatible Adapters | **Implemented** | `src/eval_platform/providers/openrouter.py`, `openai_compatible.py` | Bounded transient retries (`408/429/5xx`), secret redaction in HTTP errors, optional `logprobs`. |
| | Dynamic Website API Key Session Vault | **Implemented** | `backend/app/services/session_store.py`, `routes/providers.py` | Ephemeral in-memory per-session TTL store via `HttpOnly` cookie; never persisted to disk/browser. |
| | Dynamic OpenRouter `/models` Catalog | **Implemented** | `backend/app/services/openrouter_catalog.py` | Parses live context length, pricing, capabilities (`json_mode`, `tools`); 5-min TTL cache; static fallback if offline. |
| | Independent Generation & Judge Models | **Implemented** | `SessionCredentialStore`, `evaluation_service.py`, `judge_service.py` | Separate `generation_model` and `judge_model` tracked in run metadata. |
| **Model Playground** | Single Prompt Sandbox & Cost Estimation | **Implemented** | `routes/playground.py`, `PlaygroundPage.tsx` | Displays cost only when API usage or catalog pricing + usage exist (`Unavailable` otherwise). |
| | Side-by-Side 2-Model Comparison | **Implemented** | `POST /api/playground/compare` | Runs identical system + user prompt against two models with latency/token breakdown. |
| **Datasets** | JSONL/CSV Loader & SHA Versioning | **Implemented** | `src/eval_platform/datasets/` | Rejects duplicate IDs, malformed rows, and invalid fields. |
| | Upload, Preview & Protected Delete | **Implemented** | `routes/datasets.py`, `DatasetsPage.tsx` | Validates uploaded files before saving; protects 7 built-in benchmark datasets from deletion (`403`). |
| **Deterministic Evals** | 5 Scorers (`exact_match`, `required_facts`, `json_schema`, `citation`, `tool_usage`) | **Implemented** | `src/eval_platform/evaluation/scorers/` | Rule/syntax checks only; required-phrase matching does not prove semantic correctness. |
| | Async Background Job Tracking | **Implemented** | `backend/app/services/job_manager.py` | Bounded 2-worker `ThreadPoolExecutor` + `/api/jobs/{job_id}` polling; jobs are in-memory per server process. |
| **LLM-as-a-Judge** | Rubric Scoring (Relevance, Groundedness, Completeness) | **Implemented** | `src/eval_platform/judge/` | Groundedness is `not_applicable` (`null`) when context is absent; HTTP 400 `response_format` gracefully retries JSON-prompt mode. |
| | Human Calibration & Agreement | **Implemented** | `data/datasets/judge_calibration.jsonl`, `calibration.py`, `agreement.py` | 110 synthetic illustrative examples; calculates MAE, Cohen's kappa, Spearman correlation, and exact agreement. |
| | Judge Bias, Pairwise & Ensemble | **Implemented** | `src/eval_platform/judge/bias.py`, `ensemble.py`, `JudgeReliabilityPage.tsx` | Measures position bias (A/B swaps), verbosity inflation, self-preference delta, pairwise verdicts, and multi-judge spread flagging. |
| **RAG Pipeline** | Local TF-IDF + Optional Embedding Retrieval | **Implemented** | `src/eval_platform/rag/retrieval.py` | Selectable `"tfidf"` or `"embedding"` (`sentence-transformers` optional extra with honest offline hashed dense fallback). |
| | Retrieval Metrics & Side-by-Side Compare | **Implemented** | `src/eval_platform/rag/metrics.py`, `POST /api/rag/compare`, `EvaluatePage.tsx` | Measures Hit Rate @k, Context Precision, Context Recall, and Faithfulness (`null` when ungrounded/undefined); compares TF-IDF vs Embedding. |
| **Tools** | Safe Allowlisted Tool Registry | **Implemented** | `src/eval_platform/tools/` | `calculator` & read-only `knowledge_search` only; Pydantic arg checks + invocation logs. |
| **AI Safety** | Single-Turn Adversarial Suite + Detectors/Guardrails | **Implemented** | `src/eval_platform/safety/`, `SafetyPage.tsx` | 42 synthetic probes (incl. indirect context injection & `over_refusal`); reports ASR, FRR, OWASP LLM Top 10 tags, Hybrid Regex+LLM checks, and Prompt Mutator. |
| | Multi-Turn Adversarial Safety | **Implemented** | `src/eval_platform/safety/multi_turn.py` | Synthetic 2–3 turn attacks + SQLite `multiturn_safety_runs` persistence. |
| **Intelligence** | Regression Gate Engine (`PASS`/`FAIL`/`REVIEW`) | **Implemented** | `src/eval_platform/intelligence/regression.py` | Paired `test_case_id` analysis, compatibility warnings, statistical sample caveat. |
| | Statistical Rigor (Bootstrap CI, McNemar & Repeats) | **Implemented** | `src/eval_platform/metrics/statistics.py`, `evaluation/repeated.py` | 95% bootstrap CIs on pass rate/accuracy/F1, exact McNemar p-values on regression gates, repeated-runs flakiness check. |
| | CI/CD Regression Gate CLI & GitHub Action | **Implemented** | `src/eval_platform/ci_gate.py`, `.github/workflows/eval-gate.yml` | Exits non-zero (`2`) on `FAIL`, runs offline in Mock mode, posts PR comments, documented in `docs/ci-integration.md`. |
| | Failure Intelligence + Manual Review | **Implemented** | `src/eval_platform/intelligence/failure_analysis.py` | 10 categories; separates scorer symptoms from inferred hypotheses; SQLite `failure_reviews`. |
| | Metamorphic Robustness Testing | **Implemented** | `src/eval_platform/intelligence/metamorphic.py` | 6 perturbations + structural checks + optional judge entailment; SQLite `metamorphic_runs`. |
| | Confidence & Calibration (Brier / ECE) | **Implemented** | `src/eval_platform/intelligence/confidence.py` | Supports logprob runs, `JudgeResult.confidence`, and `confidence_calibration.jsonl`; rejects verbal confidence claims. |
| **Compare & Reports** | Multi-Model Live Benchmark + Historical Compare | **Implemented** | `POST /api/compare/models`, `POST /api/compare`, `ComparePage.tsx` | Highlights trade-offs without declaring a universal winner. |
| | Export & Download (JSON / CSV / Markdown) | **Implemented** | `routes/reports.py`, `ReportsPage.tsx` | Reads from `StorageService`; surfaces clear errors if report file was deleted externally. |
| **UX & Frontends** | React + Vite + Tailwind SaaS UI | **Implemented** | `frontend/` | Public (`/`, `/about`, `/docs`) + 9 Workspace routes (`/app/*`), persisted Beginner/Advanced switcher; legacy Streamlit removed. |
