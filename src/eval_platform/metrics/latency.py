"""Latency summary statistics computed strictly from recorded run measurements."""

from __future__ import annotations

import math
from collections.abc import Sequence

from eval_platform.metrics.schemas import LatencyStats


def compute_latency_stats(latencies_ms: Sequence[float | None]) -> LatencyStats:
    """Calculate min, max, mean, median, and P95 latency while ignoring missing values."""
    valid: list[float] = []
    missing_count = 0

    for item in latencies_ms:
        if item is None:
            missing_count += 1
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Invalid latency value: {item!r}")
        numeric = float(item)
        if not math.isfinite(numeric) or numeric < 0.0:
            raise ValueError(f"Latency must be finite and >= 0.0, got {item!r}")
        valid.append(numeric)

    if not valid:
        return LatencyStats(
            sample_count=0,
            missing_count=missing_count,
            min_ms=None,
            max_ms=None,
            mean_ms=None,
            median_ms=None,
            p95_ms=None,
            note=(
                "No latency measurements available in the supplied records. "
                "Recorded test latencies do not represent production performance."
            ),
        )

    sorted_vals = sorted(valid)
    n = len(sorted_vals)
    mean_val = sum(sorted_vals) / n
    median_val = _percentile(sorted_vals, 0.50)
    p95_val = _percentile(sorted_vals, 0.95)

    return LatencyStats(
        sample_count=n,
        missing_count=missing_count,
        min_ms=round(sorted_vals[0], 3),
        max_ms=round(sorted_vals[-1], 3),
        mean_ms=round(mean_val, 3),
        median_ms=round(median_val, 3),
        p95_ms=round(p95_val, 3),
    )


def _percentile(sorted_values: list[float], quantile: float) -> float:
    """Compute linear-interpolated quantile over a non-empty sorted sequence."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = quantile * (n - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_values[lower]
    fraction = pos - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])
