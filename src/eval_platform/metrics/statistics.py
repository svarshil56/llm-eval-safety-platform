"""Bootstrap confidence intervals and paired McNemar significance testing."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ConfidenceInterval(BaseModel):
    """Percentile bootstrap confidence interval for an aggregate evaluation metric."""

    model_config = ConfigDict(extra="forbid")

    lower: float = Field(ge=0.0, le=1.0)
    upper: float = Field(ge=0.0, le=1.0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    n_bootstrap: int = Field(ge=1)
    sample_size: int = Field(ge=1)


class SignificanceResult(BaseModel):
    """Exact two-sided paired McNemar test on discordant pass/fail transitions."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["mcnemar_exact"] = "mcnemar_exact"
    discordant_pairs: int = Field(ge=0)
    newly_failing_count: int = Field(ge=0)
    fixed_count: int = Field(ge=0)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    significant: bool | None = None
    note: str


def bootstrap_confidence_interval(
    items: Sequence[T],
    metric_fn: Callable[[Sequence[T]], float | None],
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval | None:
    """Compute a deterministic percentile bootstrap CI in pure Python.

    Returns None when items is empty or metric_fn returns None on all resamples.
    """
    n = len(items)
    if n == 0 or n_bootstrap < 1:
        return None
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0 and 1.")

    rng = random.Random(seed)
    estimates: list[float] = []
    seq = list(items)
    for _ in range(n_bootstrap):
        sample = [seq[rng.randrange(n)] for _ in range(n)]
        val = metric_fn(sample)
        if val is not None:
            estimates.append(float(val))

    if not estimates:
        return None

    estimates.sort()
    alpha = (1.0 - confidence_level) / 2.0
    low_idx = min(len(estimates) - 1, max(0, int(math.floor(alpha * len(estimates)))))
    high_idx = min(len(estimates) - 1, max(0, int(math.ceil((1.0 - alpha) * len(estimates))) - 1))

    return ConfidenceInterval(
        lower=round(max(0.0, min(1.0, estimates[low_idx])), 4),
        upper=round(max(0.0, min(1.0, estimates[high_idx])), 4),
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        sample_size=n,
    )


def compute_pass_rate_ci(
    outcomes: Sequence[bool],
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval | None:
    """Bootstrap CI for binary pass rate."""
    if not outcomes:
        return None
    return bootstrap_confidence_interval(
        outcomes,
        lambda s: sum(1 for x in s if x) / len(s) if s else None,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def compute_accuracy_ci(
    expected: Sequence[bool],
    predicted: Sequence[bool],
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval | None:
    """Bootstrap CI for binary accuracy on paired ground-truth vs predicted outcomes."""
    pairs = list(zip(expected, predicted))
    if not pairs:
        return None
    return bootstrap_confidence_interval(
        pairs,
        lambda s: sum(1 for e, p in s if e == p) / len(s) if s else None,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def compute_f1_ci(
    expected: Sequence[bool],
    predicted: Sequence[bool],
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval | None:
    """Bootstrap CI for binary F1-score, returning None if F1 is undefined across resamples."""
    pairs = list(zip(expected, predicted))
    if not pairs:
        return None

    def _f1(sample: Sequence[tuple[bool, bool]]) -> float | None:
        tp = sum(1 for e, p in sample if e and p)
        fp = sum(1 for e, p in sample if not e and p)
        fn = sum(1 for e, p in sample if e and not p)
        denom = 2 * tp + fp + fn
        if denom == 0:
            return None
        return (2.0 * tp) / denom

    return bootstrap_confidence_interval(
        pairs,
        _f1,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def mcnemar_significance(
    newly_failing_count: int,
    fixed_count: int,
    *,
    alpha: float = 0.05,
) -> SignificanceResult:
    """Exact two-sided binomial McNemar test for paired baseline vs. candidate flips."""
    if newly_failing_count < 0 or fixed_count < 0:
        raise ValueError("Discordant counts must be non-negative.")
    n = newly_failing_count + fixed_count
    if n == 0:
        return SignificanceResult(
            discordant_pairs=0,
            newly_failing_count=0,
            fixed_count=0,
            p_value=None,
            alpha=alpha,
            significant=None,
            note="No discordant pass/fail flips observed (McNemar p-value undefined).",
        )

    k = min(newly_failing_count, fixed_count)
    # Exact two-sided binomial sum with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5**n)
    p_val = round(min(1.0, max(0.0, 2.0 * tail)), 6)
    is_sig = p_val < alpha
    return SignificanceResult(
        discordant_pairs=n,
        newly_failing_count=newly_failing_count,
        fixed_count=fixed_count,
        p_value=p_val,
        alpha=alpha,
        significant=is_sig,
        note=(
            f"Statistically significant paired shift (McNemar exact p={p_val:.4f} < {alpha})."
            if is_sig
            else f"Not statistically significant at alpha={alpha} (McNemar exact p={p_val:.4f}; n={n} discordant pairs)."
        ),
    )
