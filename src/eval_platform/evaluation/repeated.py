"""Repeated evaluation runs for measuring variance on non-deterministic models."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.evaluation.runner import EvaluationRunner
from eval_platform.metrics.statistics import ConfidenceInterval, compute_pass_rate_ci


class RepeatedRunSlice(BaseModel):
    """Compact summary for one repeat within a repeated evaluation."""

    model_config = ConfigDict(extra="forbid")

    repeat_index: int = Field(ge=1)
    run_id: str
    passed_cases: int = Field(ge=0)
    total_cases: int = Field(ge=0)
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    average_latency_ms: float | None = Field(default=None, ge=0.0)


class RepeatedRunsSummary(BaseModel):
    """Aggregated variance metrics across N repeated runs on the same dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    provider: str
    model: str
    repeats: int = Field(ge=2)
    pass_rate_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    pass_rate_std: float | None = Field(default=None, ge=0.0, le=1.0)
    pass_rate_min: float | None = Field(default=None, ge=0.0, le=1.0)
    pass_rate_max: float | None = Field(default=None, ge=0.0, le=1.0)
    pass_rate_ci: ConfidenceInterval | None = None
    flaky_case_ids: list[str] = Field(default_factory=list)
    runs: list[RepeatedRunSlice] = Field(default_factory=list)


def run_repeated_evaluation(
    runner: EvaluationRunner,
    dataset_path: str | Path,
    *,
    repeats: int = 3,
    save_results: bool = False,
) -> RepeatedRunsSummary:
    """Execute a dataset N times and measure pass-rate variance and case flakiness."""
    if repeats < 2:
        raise ValueError("repeats must be >= 2 to measure variance.")

    slices: list[RepeatedRunSlice] = []
    pass_rates: list[float] = []
    outcomes_by_case: dict[str, set[bool | None]] = defaultdict(set)
    all_completed_bools: list[bool] = []
    dataset_label = str(dataset_path)
    provider = "unknown"
    model = "unknown"

    for i in range(1, repeats + 1):
        summary = runner.run(dataset_path, save_results=save_results)
        dataset_label = summary.dataset_name
        provider = summary.provider
        model = summary.model
        pr = round(summary.passed_cases / summary.total_cases, 4) if summary.total_cases else None
        if pr is not None:
            pass_rates.append(pr)
        for res in summary.results:
            outcomes_by_case[res.test_case_id].add(res.passed if res.status.value == "completed" else None)
            if res.status.value == "completed":
                all_completed_bools.append(res.passed)
        slices.append(
            RepeatedRunSlice(
                repeat_index=i,
                run_id=summary.run_id,
                passed_cases=summary.passed_cases,
                total_cases=summary.total_cases,
                pass_rate=pr,
                average_latency_ms=summary.average_latency_ms,
            )
        )

    flaky_ids = sorted(cid for cid, states in outcomes_by_case.items() if len(states) > 1)
    pr_mean = round(mean(pass_rates), 4) if pass_rates else None
    pr_std = round(stdev(pass_rates), 4) if len(pass_rates) >= 2 else None
    return RepeatedRunsSummary(
        dataset_name=dataset_label,
        provider=provider,
        model=model,
        repeats=repeats,
        pass_rate_mean=pr_mean,
        pass_rate_std=pr_std,
        pass_rate_min=min(pass_rates) if pass_rates else None,
        pass_rate_max=max(pass_rates) if pass_rates else None,
        pass_rate_ci=compute_pass_rate_ci(all_completed_bools),
        flaky_case_ids=flaky_ids,
        runs=slices,
    )
