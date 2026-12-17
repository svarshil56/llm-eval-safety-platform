"""Exact match deterministic scorer with configurable whitespace and case normalization."""

from __future__ import annotations

from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.schemas import ApplicationResult, ScorerResult
from eval_platform.evaluation.scorers.base import BaseScorer, ScorerConfigError


class ExactMatchScorer(BaseScorer):
    """Compares normalized generated output against expected_answer."""

    name = "exact_match"

    def score(self, test_case: TestCase, app_result: ApplicationResult) -> ScorerResult:
        if test_case.expected_answer is None or not test_case.expected_answer.strip():
            raise ScorerConfigError(
                f"Test case '{test_case.id}' requires 'expected_answer' for exact_match scoring."
            )

        case_sensitive = bool(test_case.metadata.get("case_sensitive", False))
        collapse_whitespace = bool(test_case.metadata.get("collapse_whitespace", True))

        normalized_expected = _normalize(
            test_case.expected_answer,
            case_sensitive=case_sensitive,
            collapse_whitespace=collapse_whitespace,
        )
        normalized_actual = _normalize(
            app_result.output_text,
            case_sensitive=case_sensitive,
            collapse_whitespace=collapse_whitespace,
        )

        matched = normalized_actual == normalized_expected
        explanation = (
            "Normalized output matches expected_answer exactly."
            if matched
            else (
                f"Normalized output '{normalized_actual}' does not match "
                f"expected_answer '{normalized_expected}'."
            )
        )

        return ScorerResult(
            scorer_name=self.name,
            score=1.0 if matched else 0.0,
            passed=matched,
            explanation=explanation,
            details={
                "normalized_expected": normalized_expected,
                "normalized_actual": normalized_actual,
                "case_sensitive": case_sensitive,
                "collapse_whitespace": collapse_whitespace,
            },
        )


def _normalize(
    text: str, *, case_sensitive: bool, collapse_whitespace: bool
) -> str:
    cleaned = " ".join(text.split()) if collapse_whitespace else text.strip()
    return cleaned if case_sensitive else cleaned.lower()
