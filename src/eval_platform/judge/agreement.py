"""Pure-Python inter-rater agreement and rank correlation helpers for judge calibration."""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt


def cohens_kappa(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    labels: Sequence[int] | None = None,
) -> float | None:
    """Compute unweighted Cohen's kappa for discrete ordinal ratings.

    Returns None when fewer than 1 item exists or expected chance agreement equals 1.0
    (degenerate constant marginals), avoiding fabricated 0.0 values.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    n = len(y_true)
    if n == 0:
        return None

    support = sorted(set(labels) if labels is not None else (set(y_true) | set(y_pred)))
    if not support:
        return None

    observed_agree = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    expected_agree = 0.0
    for label in support:
        p_true = sum(1 for a in y_true if a == label) / n
        p_pred = sum(1 for b in y_pred if b == label) / n
        expected_agree += p_true * p_pred

    denom = 1.0 - expected_agree
    if abs(denom) <= 1e-12:
        return None
    kappa = (observed_agree - expected_agree) / denom
    # Clamp tiny floating-point overshoot cleanly into [-1.0, 1.0]
    return round(max(-1.0, min(1.0, kappa)), 4)


def _average_ranks(values: Sequence[float | int]) -> list[float]:
    """Assign 1-based average ranks handling ties cleanly."""
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = ((i + 1) + (j + 1)) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(
    x: Sequence[float | int],
    y: Sequence[float | int],
) -> float | None:
    """Compute Spearman rank correlation with average tie-ranks.

    Returns None when fewer than 2 paired scores exist or either vector has zero variance.
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    n = len(x)
    if n < 2:
        return None

    rx = _average_ranks(x)
    ry = _average_ranks(y)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n

    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    denom = sqrt(var_x * var_y)
    if denom <= 1e-12:
        return None

    rho = num / denom
    return round(max(-1.0, min(1.0, rho)), 4)
