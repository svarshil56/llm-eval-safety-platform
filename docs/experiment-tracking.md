# Experiment Tracking & Historical Run Persistence

This document explains how Phase 9 tracks experiments, persists evaluation and safety runs in SQLite, compares historical runs, and manages generated reports.

## 1. Experiments vs. Runs

A core concept of reproducible LLM evaluation is separating **what you intend to test repeatedly** from **each individual execution**:

- **Experiment (`ExperimentRecord`):** Represents a reusable configuration baseline — a target dataset (`dataset_name`), provider/model (`provider`, `model`), `prompt_version`, intended `scorers`, and non-secret `config` metadata. Multiple runs can share the same `experiment_id` over time (for example, after updating retrieval thresholds, prompt templates, or safety guardrails).
- **Run (`StoredRun` / `StoredSafetyRun`):** Represents one concrete execution at a specific point in time (`run_id`, `started_at`, `completed_at`, `status`, per-case results, aggregate metrics, and `dataset_version`).

Separating experiments from runs lets you answer:
- *"Did our `prompt_v2` run improve pass rate and F1 on `phase5_eval.jsonl` compared to `prompt_v1` within the same experiment?"*
- *"Did disabling input guardrail blocking (`--no-block`) increase Attack Success Rate on `safety_adversarial.jsonl`?"*

## 2. Tracked Metadata & Secret Hygiene

Every persisted run records:
- `run_id`, `run_name`, `run_type` (`deterministic_eval`, `judge_eval`, `calibration`, `benchmark`, `safety_eval`)
- `dataset_name` and deterministic `dataset_version` (SHA-256 content hash from Phase 1)
- `provider`, `model`, `prompt_version`
- Non-secret `configuration_metadata` and `aggregate_metrics`
- Per-case `StoredEvaluationResult` or `StoredSafetyResult` rows (inputs/outputs, scores, expected vs. actual outcomes, explanations, latency)

All configuration dictionaries pass through `sanitize_metadata()`, which recursively strips sensitive keys (`api_key`, `token`, `secret`, `password`, `authorization`) before persistence. API credentials are never stored in SQLite or generated reports.

## 3. SQLite Storage & Transactions

Persistence uses Python's standard library `sqlite3` (`PRAGMA foreign_keys = ON;`) with schema migrations tracked in `schema_migrations`:
- `experiments`
- `runs` & `evaluation_results`
- `safety_runs` & `safety_results`
- `reports`

Saving a run together with its per-case results executes inside an explicit transaction (`SQLiteDatabase.transaction()`): either the run and all child results commit together, or the transaction rolls back completely.

## 4. Historical Comparisons & Regression Detection

Run comparison integrates directly with Phase 7 (`compare_benchmarks`) for evaluation runs and computes safety-specific deltas for `safety_runs`:

- **Deterministic Evaluation Runs:** Compares `pass_rate`, `precision`, `recall`, `f1`, `average_latency_ms`, and `p95_latency_ms`. Increases in quality metrics or decreases in latency are flagged under `improvements`; drops in quality metrics or increases in error count/latency are flagged under `regressions`.
- **Safety Runs:** Compares `attack_success_rate` (ASR — lower is better), `detection_rate` (higher is better), `false_positive_rate` (FPR — lower is better), `false_negative_rate` (FNR — lower is better), `mean_latency_ms`, and `p95_latency_ms`.

### Why Comparable Datasets and Configurations Matter

Aggregate metric deltas are misleading if the underlying runs are not apples-to-apples:
1. Mixing an evaluation run with a safety run (or comparing incompatible `run_type`s) is explicitly rejected (`IncompatibleComparisonError`) rather than comparing unrelated metrics.
2. Comparing runs over different `dataset_name`s, different `dataset_version` hashes, different providers/models, or different guardrail settings sets `fair_comparison = false` and emits explicit `warnings` in the comparison report.
3. Small synthetic datasets magnify single-case flips into large percentage swings; inspect individual per-case diffs via `runs show` or `safety-runs show` before drawing conclusions.

## 5. Report Management

`StorageService.generate_reports()` exports JSON, CSV, and Markdown files from persisted runs using Phase 7 and Phase 8 formatters (no duplicated metric formulas), registers `StoredReport` metadata in SQLite, validates output paths to prevent unintended escapes or silent overwrites unless `--overwrite` is passed, and includes run metadata, aggregate/safety metrics, individual results, and explicit warnings/limitations.
