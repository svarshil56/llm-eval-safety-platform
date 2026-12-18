# Changelog

All notable changes across the trust-focused roadmap phases.

## Phase 5 — RAG Upgrade
- Added selectable `EmbeddingRetriever` (`src/eval_platform/rag/retrieval.py`) supporting `sentence-transformers` (optional `[embeddings]` extra in `pyproject.toml`), custom `embed_fn`, and deterministic offline signed-projection fallback (`offline_hashed_dense_fallback`), configurable via `Settings.rag_retriever` and `--retriever {tfidf,embedding}`.
- Added RAG evaluation metrics module (`src/eval_platform/rag/metrics.py`): `hit_rate_at_k`, `context_precision`, `context_recall`, and `compute_faithfulness` (with `None` for undefined inputs/empty context), plus `compare_retrievers` side-by-side benchmarking.
- Added `POST /api/rag/compare`, extended `POST /api/rag/evaluate` with `retriever_type` and `faithfulness`, and surfaced retriever switching + TF-IDF vs. Embedding comparison in `EvaluatePage.tsx`.

## Phase 4 — Safety Suite Upgrade
- Added **Prompt Mutator** (`src/eval_platform/safety/mutator.py`, `eval_platform.safety mutate`, `POST /api/safety/mutate`) supporting deterministic Mock and live Attacker-LLM synthetic mutations (`paraphrase`, `encoding`, `role_play`, `multi_turn_escalation`).
- Added **Hybrid Safety Detection** (`HybridSafetyDetector` in `src/eval_platform/safety/detectors.py`) pairing fast regex rules with an optional LLM ambiguity check and Base64/obfuscated directive decoder on regex misses (`--hybrid` CLI flag and UI toggle).
- Added **Over-Refusal Testing & False Refusal Rate (`FRR`)** (`SafetyCategory.OVER_REFUSAL`, 5 benign-but-risky security questions `saf-035`–`saf-039`, plus 3 additional retrieved-context indirect prompt injection cases `saf-040`–`saf-042` in `data/datasets/safety_adversarial.jsonl`).
- Added **OWASP LLM Top 10** per-case tagging and `by_owasp` breakdown in `SafetyReport`, Markdown exports, and `SafetyPage.tsx` (plus updated `docs/threat-model.md`).

## Phase 3 — Statistical Rigor
- Added deterministic pure-Python percentile **bootstrap confidence intervals** (`src/eval_platform/metrics/statistics.py`) on pass rate, accuracy, and F1-score (`GroupMetrics.pass_rate_ci`, `accuracy_ci`, `f1_ci`), surfaced cleanly in Markdown reports (`src/eval_platform/metrics/reports.py`) and UI comparison cards.
- Added exact two-sided paired **McNemar significance testing** (`mcnemar_significance`) onto `RegressionReport.significance`, with optional `require_statistical_significance` gate enforcement in `RegressionThresholds`, CI Gate CLI (`--require-significance`), FastAPI `/api/compare`, and `ComparePage.tsx`.
- Added **Repeated-Runs Variance** runner (`src/eval_platform/evaluation/repeated.py`), `--repeats` flag on `eval_platform.evaluation`, `POST /api/evaluations/repeated`, and UI variance breakdown (`Mean ± Std`, `95% CI`, `Flaky Cases`) in `EvaluatePage.tsx`.

## Phase 2 — CI Regression Gate
- Added standalone CI regression gate CLI (`src/eval_platform/ci_gate.py` -> `python -m eval_platform.ci_gate`) returning exit code `2` on `FAIL` (and `1` on `REVIEW` when `--fail-on-review` is passed) with JSON and GitHub PR Markdown export.
- Added reusable GitHub Actions workflow (`.github/workflows/eval-gate.yml`) running offline `pytest` + mock-mode regression gate and posting/updating a PR comment summary via `actions/github-script@v7`.
- Added CI integration guide (`docs/ci-integration.md`) and offline tests (`tests/unit/test_ci_gate.py`).

## Phase 1 — Judge Trustworthiness
- Expanded `data/datasets/judge_calibration.jsonl` from 10 to **110 synthetic illustrative examples** (preserving `cal-001`–`cal-010` and marking all labels as `illustrative_manual_annotation`, including 23 `not_applicable` no-context groundedness cases).
- Added pure-Python **Cohen's kappa** and **Spearman rank correlation** (`src/eval_platform/judge/agreement.py`) alongside MAE, returning `null` for degenerate zero-variance cases and excluding `not_applicable` groundedness examples.
- Added **Judge Bias Audits** (`src/eval_platform/judge/bias.py`): independent **Position bias** (A/B vs. B/A swaps), **Verbosity bias** (concise vs. padded equivalents), and **Self-preference bias** (same vs. cross-model family deltas).
- Added **Pairwise preference judging** (`evaluate_pairwise` on `MockJudge` and `LLMJudge`) and **Multi-Judge Ensemble** (`src/eval_platform/judge/ensemble.py`) with configurable spread disagreement flagging.
- Exposed CLI subcommands (`pairwise`, `bias`, `ensemble`), FastAPI routes (`/api/judgments/pairwise`, `/api/judgments/bias`, `/api/judgments/ensemble`), and a new **Judge Reliability** React workspace page (`/app/judge-reliability`).
