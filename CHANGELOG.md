# Changelog

All notable changes across the trust-focused roadmap phases.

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
