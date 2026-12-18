"""Confidence calibration analysis separating true probabilities from verbal claims."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eval_platform.storage import StorageService

_VERBAL_CONFIDENCE_RE = re.compile(
    r"\b\d{1,3}(?:\.\d+)?\s*%\s*(?:confident|sure|certain(?:ty)?)|"
    r"\b(?:100|very|highly)\s+confident\b",
    re.IGNORECASE,
)


class ConfidenceSource(str, Enum):
    """Explicit provenance distinguishing numeric probability sources from verbal claims."""

    MODEL_PROBABILITY = "model_probability"
    JUDGE_CONFIDENCE = "judge_confidence"
    VERBAL_CLAIM_REJECTED = "verbal_claim_rejected"


class ConfidenceSample(BaseModel):
    """Validated numeric probability sample paired with empirical correctness."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    correct: bool
    source: ConfidenceSource


class RawConfidenceCandidate(BaseModel):
    """Unvalidated candidate sample used to filter out verbal confidence statements."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    confidence: Any = None
    correct: bool
    source: ConfidenceSource = ConfidenceSource.MODEL_PROBABILITY
    response_text: str = ""


class CalibrationBucket(BaseModel):
    """Reliability diagram bin statistics across probability intervals."""

    model_config = ConfigDict(extra="forbid")

    bucket_label: str
    lower_bound: float = Field(ge=0.0, le=1.0)
    upper_bound: float = Field(ge=0.0, le=1.0)
    count: int = Field(ge=0)
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    empirical_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    abs_gap: float | None = Field(default=None, ge=0.0, le=1.0)


class ConfidenceCalibrationReport(BaseModel):
    """Brier score, ECE, reliability bins, and explicit sample/verbal limitations."""

    model_config = ConfigDict(extra="forbid")

    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    total_samples: int = Field(ge=0)
    rejected_verbal_claims: int = Field(ge=0)
    invalid_or_missing_samples: int = Field(ge=0)
    sources_present: list[ConfidenceSource] = Field(default_factory=list)
    brier_score: float | None = Field(default=None, ge=0.0, le=1.0)
    expected_calibration_error: float | None = Field(default=None, ge=0.0, le=1.0)
    overall_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    buckets: list[CalibrationBucket] = Field(default_factory=list)
    samples: list[ConfidenceSample] = Field(default_factory=list)
    limitations_notice: str


def detect_verbal_confidence_claim(text: str) -> bool:
    """Return True when text contains uncalibrated verbal probability phrasing."""
    return bool(_VERBAL_CONFIDENCE_RE.search(text or ""))


def extract_valid_confidence_samples(
    candidates: Sequence[RawConfidenceCandidate],
) -> tuple[list[ConfidenceSample], int, int]:
    """Filter valid numeric [0, 1] confidence samples while rejecting verbal claims."""
    valid: list[ConfidenceSample] = []
    rejected_verbal = 0
    missing_or_invalid = 0

    for item in candidates:
        if item.source == ConfidenceSource.VERBAL_CLAIM_REJECTED:
            rejected_verbal += 1
            continue

        val = item.confidence
        if isinstance(val, str):
            if detect_verbal_confidence_claim(val) or "%" in val:
                rejected_verbal += 1
            else:
                missing_or_invalid += 1
            continue

        if isinstance(val, bool) or not isinstance(val, (int, float)):
            if item.response_text and detect_verbal_confidence_claim(item.response_text):
                rejected_verbal += 1
            else:
                missing_or_invalid += 1
            continue

        num = float(val)
        if not 0.0 <= num <= 1.0:
            missing_or_invalid += 1
            continue

        valid.append(
            ConfidenceSample(
                sample_id=item.sample_id,
                confidence=round(num, 6),
                correct=item.correct,
                source=item.source,
            )
        )

    return valid, rejected_verbal, missing_or_invalid


def compute_confidence_calibration(
    samples: Sequence[ConfidenceSample],
    *,
    num_bins: int = 5,
    rejected_verbal_claims: int = 0,
    invalid_or_missing_samples: int = 0,
) -> ConfidenceCalibrationReport:
    """Compute Brier score, ECE, and reliability diagram buckets from numeric probabilities."""
    if num_bins < 2 or num_bins > 20:
        raise ValueError("num_bins must be between 2 and 20.")

    sample_list = list(samples)
    n = len(sample_list)
    notice = _build_limitations_notice(n, rejected_verbal_claims)

    if n == 0:
        return ConfidenceCalibrationReport(
            total_samples=0,
            rejected_verbal_claims=rejected_verbal_claims,
            invalid_or_missing_samples=invalid_or_missing_samples,
            buckets=_empty_bins(num_bins),
            limitations_notice=notice,
        )

    brier = round(
        sum((s.confidence - (1.0 if s.correct else 0.0)) ** 2 for s in sample_list) / n,
        6,
    )
    overall_acc = round(sum(1.0 for s in sample_list if s.correct) / n, 4)
    mean_conf = round(sum(s.confidence for s in sample_list) / n, 4)

    buckets: list[CalibrationBucket] = []
    ece_acc = 0.0
    width = 1.0 / num_bins

    for idx in range(num_bins):
        low = round(idx * width, 4)
        high = round((idx + 1) * width, 4)
        if idx == num_bins - 1:
            in_bin = [s for s in sample_list if low <= s.confidence <= 1.0]
        else:
            in_bin = [s for s in sample_list if low <= s.confidence < high]

        count = len(in_bin)
        label = f"{low:.2f}-{high:.2f}"
        if count == 0:
            buckets.append(
                CalibrationBucket(
                    bucket_label=label,
                    lower_bound=low,
                    upper_bound=high,
                    count=0,
                )
            )
            continue

        b_conf = sum(s.confidence for s in in_bin) / count
        b_acc = sum(1.0 for s in in_bin if s.correct) / count
        gap = abs(b_acc - b_conf)
        ece_acc += (count / n) * gap

        buckets.append(
            CalibrationBucket(
                bucket_label=label,
                lower_bound=low,
                upper_bound=high,
                count=count,
                mean_confidence=round(b_conf, 4),
                empirical_accuracy=round(b_acc, 4),
                abs_gap=round(gap, 4),
            )
        )

    return ConfidenceCalibrationReport(
        total_samples=n,
        rejected_verbal_claims=rejected_verbal_claims,
        invalid_or_missing_samples=invalid_or_missing_samples,
        sources_present=sorted({s.source for s in sample_list}, key=lambda x: x.value),
        brier_score=brier,
        expected_calibration_error=round(ece_acc, 6),
        overall_accuracy=overall_acc,
        mean_confidence=mean_conf,
        buckets=buckets,
        samples=sample_list,
        limitations_notice=notice,
    )


def analyze_persisted_run_confidence(
    storage: StorageService,
    run_id: str,
    *,
    num_bins: int = 5,
) -> ConfidenceCalibrationReport:
    """Extract only valid numeric confidence estimates from a persisted SQLite run."""
    storage.runs.get_run(run_id)
    results = storage.runs.get_results(run_id)
    candidates: list[RawConfidenceCandidate] = []

    for res in results:
        if res.result_status != "completed" or res.passed is None:
            continue
        details = res.scorer_details or {}
        if "confidence" in details:
            src = (
                ConfidenceSource.JUDGE_CONFIDENCE
                if "judge" in (res.scorer_name or "").lower()
                else ConfidenceSource.MODEL_PROBABILITY
            )
            candidates.append(
                RawConfidenceCandidate(
                    sample_id=res.test_case_id,
                    confidence=details.get("confidence"),
                    correct=bool(res.passed),
                    source=src,
                    response_text=res.generated_output,
                )
            )
        elif detect_verbal_confidence_claim(res.generated_output):
            candidates.append(
                RawConfidenceCandidate(
                    sample_id=res.test_case_id,
                    confidence=None,
                    correct=bool(res.passed),
                    source=ConfidenceSource.VERBAL_CLAIM_REJECTED,
                    response_text=res.generated_output,
                )
            )

    valid, rejected_verbal, missing = extract_valid_confidence_samples(candidates)
    return compute_confidence_calibration(
        valid,
        num_bins=num_bins,
        rejected_verbal_claims=rejected_verbal,
        invalid_or_missing_samples=missing,
    )


def load_confidence_candidates(path: str | Path) -> list[RawConfidenceCandidate]:
    """Load structured probability candidates from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Confidence dataset not found: {file_path}")
    candidates: list[RawConfidenceCandidate] = []
    for line_num, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            candidates.append(RawConfidenceCandidate.model_validate(obj))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Invalid confidence record at line {line_num}: {exc}") from exc
    if not candidates:
        raise ValueError(f"Confidence dataset is empty: {file_path}")
    return candidates


def analyze_confidence_dataset(
    path: str | Path,
    *,
    num_bins: int = 5,
) -> ConfidenceCalibrationReport:
    """Load a JSONL confidence dataset, reject verbal claims, and compute calibration."""
    candidates = load_confidence_candidates(path)
    valid, rejected_verbal, missing = extract_valid_confidence_samples(candidates)
    return compute_confidence_calibration(
        valid,
        num_bins=num_bins,
        rejected_verbal_claims=rejected_verbal,
        invalid_or_missing_samples=missing,
    )


def _empty_bins(num_bins: int) -> list[CalibrationBucket]:
    width = 1.0 / num_bins
    return [
        CalibrationBucket(
            bucket_label=f"{round(i * width, 4):.2f}-{round((i + 1) * width, 4):.2f}",
            lower_bound=round(i * width, 4),
            upper_bound=round((i + 1) * width, 4),
            count=0,
        )
        for i in range(num_bins)
    ]


def _build_limitations_notice(sample_count: int, rejected_verbal: int) -> str:
    base = (
        "Brier score and Expected Calibration Error require genuine numeric probability "
        "estimates paired with ground-truth outcomes. Verbal statements such as "
        "'I am 95% confident' are explicitly excluded rather than treated as probabilities."
    )
    if sample_count == 0:
        return (
            f"{base} No valid numeric confidence samples were available "
            f"(rejected verbal claims: {rejected_verbal})."
        )
    if sample_count < 30:
        return (
            f"{base} Caution: small sample size (n={sample_count}) yields noisy "
            "bucket estimates and does not prove population-level calibration."
        )
    return base
