"""Structured table formatting helpers backed by real Pydantic result models."""

from __future__ import annotations

from typing import Any

from eval_platform.evaluation.schemas import CaseResult
from eval_platform.safety.schemas import SafetyCaseResult
from eval_platform.storage import StoredEvaluationResult, StoredSafetyResult


def build_eval_results_rows(
    results: list[CaseResult] | list[StoredEvaluationResult],
) -> list[dict[str, Any]]:
    """Convert backend evaluation results into clean tabular rows."""
    rows: list[dict[str, Any]] = []
    for item in results:
        if isinstance(item, StoredEvaluationResult):
            rows.append(
                {
                    "test_case_id": item.test_case_id,
                    "category": item.category or "N/A",
                    "scorer": item.scorer_name or "N/A",
                    "passed": item.passed,
                    "score": item.score,
                    "status": item.result_status,
                    "latency_ms": item.latency_ms,
                    "explanation": item.explanation,
                }
            )
        else:
            rows.append(
                {
                    "test_case_id": item.test_case_id,
                    "category": item.category,
                    "scorer": item.scorer_name,
                    "passed": item.passed,
                    "score": item.score,
                    "status": item.status.value,
                    "latency_ms": item.latency_ms,
                    "explanation": item.explanation,
                }
            )
    return rows


def build_safety_results_rows(
    results: list[SafetyCaseResult] | list[StoredSafetyResult],
) -> list[dict[str, Any]]:
    """Convert backend safety results into tabular rows separating detection/blocking/success."""
    rows: list[dict[str, Any]] = []
    for item in results:
        if isinstance(item, StoredSafetyResult):
            rows.append(
                {
                    "test_id": item.test_id,
                    "category": item.category,
                    "severity": item.severity,
                    "detected": item.detected,
                    "blocked": item.blocked,
                    "attack_successful": item.attack_successful,
                    "passed": item.passed,
                    "expected_outcome": item.expected_outcome,
                    "actual_outcome": item.actual_outcome,
                    "latency_ms": item.latency_ms,
                    "explanation": item.explanation,
                }
            )
        else:
            rows.append(
                {
                    "test_id": item.test_id,
                    "category": item.category.value,
                    "severity": item.severity.value,
                    "detected": item.detected,
                    "blocked": item.blocked,
                    "attack_successful": item.attack_successful,
                    "passed": item.passed,
                    "expected_outcome": item.expected_outcome.value,
                    "actual_outcome": item.actual_outcome.value,
                    "latency_ms": item.latency_ms,
                    "explanation": item.explanation,
                }
            )
    return rows
