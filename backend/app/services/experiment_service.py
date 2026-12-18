"""Service functions querying Phase 9 SQLite persistence for Overview and History pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.app.config import get_storage_service
from eval_platform.storage import (
    ExperimentRecord,
    HistoricalComparison,
    RunStatus,
    RunType,
    StoredEvaluationResult,
    StoredRun,
    StoredSafetyResult,
    StoredSafetyRun,
)


class OverviewMetrics(BaseModel):
    """Real database-derived metrics and breakdown tables for the Overview page."""

    model_config = ConfigDict(extra="forbid")

    total_eval_runs: int = 0
    total_evaluated_examples: int = 0
    overall_pass_rate: float | None = None
    mean_eval_latency_ms: float | None = None
    total_safety_runs: int = 0
    latest_run_id: str | None = None
    latest_run_status: str | None = None
    latest_run_type: str | None = None
    total_passed_examples: int = 0
    total_failed_examples: int = 0
    total_error_examples: int = 0
    eval_trend_rows: list[dict[str, Any]] = Field(default_factory=list)
    dataset_rows: list[dict[str, Any]] = Field(default_factory=list)
    provider_model_rows: list[dict[str, Any]] = Field(default_factory=list)
    safety_category_rows: list[dict[str, Any]] = Field(default_factory=list)
    recent_runs: list[dict[str, Any]] = Field(default_factory=list)


def load_overview_metrics(db_path: str | Path | None = None) -> OverviewMetrics:
    """Load real aggregate KPIs and chart tables from persisted SQLite runs."""
    storage = get_storage_service(db_path=db_path)
    eval_runs = storage.runs.list_runs(limit=500)
    safety_runs = storage.safety_runs.list_safety_runs(limit=500)

    if not eval_runs and not safety_runs:
        return OverviewMetrics()

    # Evaluation KPIs computed strictly from stored evaluation runs
    total_eval_runs = len(eval_runs)
    total_examples = sum(r.total_examples for r in eval_runs)
    total_passed = sum(r.passed_examples for r in eval_runs)
    total_failed = sum(r.failed_examples for r in eval_runs)
    total_errored = sum(r.error_examples for r in eval_runs)

    completed_eval = total_passed + total_failed
    overall_pass_rate = (
        round(total_passed / completed_eval, 4) if completed_eval > 0 else None
    )

    latencies: list[float] = []
    for run in eval_runs:
        lat = _extract_mean_latency(run)
        if lat is not None:
            latencies.append(lat)
    mean_eval_latency = (
        round(sum(latencies) / len(latencies), 3) if latencies else None
    )

    # Latest run across both eval and safety runs
    latest_candidates: list[tuple[Any, str, str, str]] = [
        (r.started_at, r.run_id, r.status.value, r.run_type.value) for r in eval_runs
    ] + [
        (s.started_at, s.safety_run_id, "completed", RunType.SAFETY_EVAL.value)
        for s in safety_runs
    ]
    latest_candidates.sort(key=lambda item: item[0], reverse=True)
    _, latest_id, latest_status, latest_type = latest_candidates[0]

    # Chronological evaluation performance & F1 trends
    eval_trend_rows: list[dict[str, Any]] = []
    dataset_acc: dict[str, dict[str, int]] = {}
    model_acc: dict[str, dict[str, int]] = {}

    for run in sorted(eval_runs, key=lambda r: r.started_at):
        completed = run.passed_examples + run.failed_examples
        pass_rate = round(run.passed_examples / completed, 4) if completed > 0 else None
        f1_score = _extract_f1_score(run)
        eval_trend_rows.append(
            {
                "started_at": run.started_at.isoformat(),
                "run_id": run.run_id,
                "run_type": run.run_type.value,
                "dataset": run.dataset_name or "unknown",
                "provider_model": f"{run.provider or 'unknown'} / {run.model or 'unknown'}",
                "pass_rate": pass_rate,
                "f1_score": f1_score,
                "mean_latency_ms": _extract_mean_latency(run),
            }
        )

        ds_key = run.dataset_name or "unknown"
        ds_bucket = dataset_acc.setdefault(
            ds_key, {"runs": 0, "total": 0, "passed": 0, "failed": 0, "errors": 0}
        )
        ds_bucket["runs"] += 1
        ds_bucket["total"] += run.total_examples
        ds_bucket["passed"] += run.passed_examples
        ds_bucket["failed"] += run.failed_examples
        ds_bucket["errors"] += run.error_examples

        pm_key = f"{run.provider or 'unknown'} / {run.model or 'unknown'}"
        pm_bucket = model_acc.setdefault(
            pm_key, {"runs": 0, "total": 0, "passed": 0, "failed": 0, "errors": 0}
        )
        pm_bucket["runs"] += 1
        pm_bucket["total"] += run.total_examples
        pm_bucket["passed"] += run.passed_examples
        pm_bucket["failed"] += run.failed_examples
        pm_bucket["errors"] += run.error_examples

    dataset_rows = [
        {
            "dataset": name,
            "runs": counts["runs"],
            "total_examples": counts["total"],
            "passed": counts["passed"],
            "failed": counts["failed"],
            "errors": counts["errors"],
            "pass_rate": (
                round(counts["passed"] / (counts["passed"] + counts["failed"]), 4)
                if (counts["passed"] + counts["failed"]) > 0
                else None
            ),
        }
        for name, counts in sorted(dataset_acc.items())
    ]

    provider_model_rows = [
        {
            "provider_model": name,
            "runs": counts["runs"],
            "total_examples": counts["total"],
            "passed": counts["passed"],
            "failed": counts["failed"],
            "errors": counts["errors"],
            "pass_rate": (
                round(counts["passed"] / (counts["passed"] + counts["failed"]), 4)
                if (counts["passed"] + counts["failed"]) > 0
                else None
            ),
        }
        for name, counts in sorted(model_acc.items())
    ]

    # Safety category breakdown aggregated cleanly across stored safety runs (separate from eval)
    safety_cat_acc: dict[str, dict[str, int]] = {}
    for srun in safety_runs:
        for cat_name, breakdown in srun.category_results.items():
            if not isinstance(breakdown, dict):
                continue
            bucket = safety_cat_acc.setdefault(
                cat_name,
                {"total": 0, "passed": 0, "failed": 0, "blocked": 0, "successful_attacks": 0},
            )
            bucket["total"] += int(breakdown.get("total_cases", 0))
            bucket["passed"] += int(breakdown.get("passed_cases", 0))
            bucket["failed"] += int(breakdown.get("failed_cases", 0))
            bucket["blocked"] += int(breakdown.get("blocked_cases", 0))
            bucket["successful_attacks"] += int(breakdown.get("successful_attacks", 0))

    safety_category_rows = [
        {
            "category": cat,
            "total_cases": c["total"],
            "passed_cases": c["passed"],
            "failed_cases": c["failed"],
            "blocked_cases": c["blocked"],
            "successful_attacks": c["successful_attacks"],
            "defense_pass_rate": round(c["passed"] / c["total"], 4) if c["total"] > 0 else None,
        }
        for cat, c in sorted(safety_cat_acc.items())
    ]

    # Recent runs combined view sorted newest-first
    recent_entries: list[tuple[Any, dict[str, Any]]] = []
    for r in eval_runs:
        comp = r.passed_examples + r.failed_examples
        recent_entries.append(
            (
                r.started_at,
                {
                    "run_id": r.run_id,
                    "kind": "evaluation",
                    "run_type": r.run_type.value,
                    "dataset": r.dataset_name or "unknown",
                    "provider": r.provider or "unknown",
                    "model": r.model or "unknown",
                    "status": r.status.value,
                    "total_cases": r.total_examples,
                    "passed": r.passed_examples,
                    "failed": r.failed_examples,
                    "pass_rate": round(r.passed_examples / comp, 4) if comp > 0 else None,
                    "started_at": r.started_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                },
            )
        )
    for s in safety_runs:
        recent_entries.append(
            (
                s.started_at,
                {
                    "run_id": s.safety_run_id,
                    "kind": "safety",
                    "run_type": RunType.SAFETY_EVAL.value,
                    "dataset": s.dataset_name,
                    "provider": s.provider,
                    "model": s.model,
                    "status": "completed",
                    "total_cases": s.total_cases,
                    "passed": s.passed_cases,
                    "failed": s.failed_cases,
                    "pass_rate": (
                        round(s.passed_cases / s.total_cases, 4) if s.total_cases > 0 else None
                    ),
                    "started_at": s.started_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                },
            )
        )
    recent_entries.sort(key=lambda pair: pair[0], reverse=True)

    return OverviewMetrics(
        total_eval_runs=total_eval_runs,
        total_evaluated_examples=total_examples,
        overall_pass_rate=overall_pass_rate,
        mean_eval_latency_ms=mean_eval_latency,
        total_safety_runs=len(safety_runs),
        latest_run_id=latest_id,
        latest_run_status=latest_status,
        latest_run_type=latest_type,
        total_passed_examples=total_passed,
        total_failed_examples=total_failed,
        total_error_examples=total_errored,
        eval_trend_rows=eval_trend_rows,
        dataset_rows=dataset_rows,
        provider_model_rows=provider_model_rows,
        safety_category_rows=safety_category_rows,
        recent_runs=[row for _, row in recent_entries[:15]],
    )


def create_tracked_experiment(
    *,
    name: str,
    description: str = "",
    dataset_name: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
    scorers: list[str] | None = None,
    db_path: str | Path | None = None,
) -> ExperimentRecord:
    """Create and persist a new ExperimentRecord in SQLite."""
    storage = get_storage_service(db_path=db_path)
    return storage.experiments.create(
        name=name,
        description=description,
        dataset_name=dataset_name or None,
        provider=provider or None,
        model=model or None,
        prompt_version=prompt_version or None,
        scorers=scorers or [],
    )


def list_tracked_experiments(
    *, db_path: str | Path | None = None, limit: int = 100
) -> list[ExperimentRecord]:
    """List persisted ExperimentRecord items ordered newest-first."""
    storage = get_storage_service(db_path=db_path)
    return storage.experiments.list_experiments(limit=limit)


def list_tracked_runs(
    *,
    dataset_name: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    status: RunStatus | None = None,
    run_type: RunType | None = None,
    experiment_id: str | None = None,
    limit: int = 100,
    db_path: str | Path | None = None,
) -> list[StoredRun]:
    """List persisted evaluation runs matching optional filters."""
    storage = get_storage_service(db_path=db_path)
    return storage.runs.list_runs(
        dataset_name=dataset_name or None,
        model=model or None,
        provider=provider or None,
        status=status,
        run_type=run_type,
        experiment_id=experiment_id or None,
        limit=limit,
    )


def list_tracked_safety_runs(
    *,
    dataset_name: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    experiment_id: str | None = None,
    limit: int = 100,
    db_path: str | Path | None = None,
) -> list[StoredSafetyRun]:
    """List persisted adversarial safety runs matching optional filters."""
    storage = get_storage_service(db_path=db_path)
    return storage.safety_runs.list_safety_runs(
        dataset_name=dataset_name or None,
        model=model or None,
        provider=provider or None,
        experiment_id=experiment_id or None,
        limit=limit,
    )


def get_run_with_results(
    run_id: str, *, db_path: str | Path | None = None
) -> tuple[StoredRun, list[StoredEvaluationResult]]:
    """Fetch a persisted evaluation run together with its case results."""
    storage = get_storage_service(db_path=db_path)
    return storage.runs.get_run(run_id), storage.runs.get_results(run_id)


def get_safety_run_with_results(
    safety_run_id: str, *, db_path: str | Path | None = None
) -> tuple[StoredSafetyRun, list[StoredSafetyResult]]:
    """Fetch a persisted safety run together with its adversarial case results."""
    storage = get_storage_service(db_path=db_path)
    return (
        storage.safety_runs.get_safety_run(safety_run_id),
        storage.safety_runs.get_safety_results(safety_run_id),
    )


def compare_runs_by_id(
    baseline_run_id: str,
    candidate_run_id: str,
    *,
    db_path: str | Path | None = None,
) -> HistoricalComparison:
    """Compare two persisted evaluation runs or two persisted safety runs."""
    storage = get_storage_service(db_path=db_path)
    return storage.compare_runs(baseline_run_id, candidate_run_id)


def _extract_mean_latency(run: StoredRun) -> float | None:
    agg = run.aggregate_metrics
    if not isinstance(agg, dict):
        return None
    if isinstance(agg.get("latency_ms"), (int, float)):
        return float(agg["latency_ms"])
    by_ds = agg.get("by_dataset")
    if isinstance(by_ds, dict):
        for group in by_ds.values():
            if isinstance(group, dict):
                lat = group.get("latency")
                if isinstance(lat, dict) and isinstance(lat.get("mean_ms"), (int, float)):
                    return float(lat["mean_ms"])
    return None


def _extract_f1_score(run: StoredRun) -> float | None:
    agg = run.aggregate_metrics
    if not isinstance(agg, dict):
        return None
    by_ds = agg.get("by_dataset")
    if isinstance(by_ds, dict):
        f1_values: list[float] = []
        for group in by_ds.values():
            if isinstance(group, dict):
                clf = group.get("classification")
                if isinstance(clf, dict) and isinstance(clf.get("f1_score"), (int, float)):
                    f1_values.append(float(clf["f1_score"]))
        if f1_values:
            return round(sum(f1_values) / len(f1_values), 4)
    return None
