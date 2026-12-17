"""Required facts/phrases deterministic scorer."""

from __future__ import annotations

from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.schemas import ApplicationResult, ScorerResult
from eval_platform.evaluation.scorers.base import BaseScorer, ScorerConfigError


class RequiredFactsScorer(BaseScorer):
    """Checks whether all required phrases appear in the generated output."""

    name = "required_facts"

    def score(self, test_case: TestCase, app_result: ApplicationResult) -> ScorerResult:
        if not test_case.expected_phrases:
            raise ScorerConfigError(
                f"Test case '{test_case.id}' requires non-empty 'expected_phrases' for required_facts scoring."
            )

        case_sensitive = bool(test_case.metadata.get("case_sensitive", False))
        normalized_output = _normalize(app_result.output_text, case_sensitive=case_sensitive)

        found: list[str] = []
        missing: list[str] = []

        for phrase in test_case.expected_phrases:
            needle = _normalize(phrase, case_sensitive=case_sensitive)
            if needle in normalized_output:
                found.append(phrase)
            else:
                missing.append(phrase)

        total = len(test_case.expected_phrases)
        ratio = round(len(found) / total, 4)
        passed = len(missing) == 0

        if passed:
            explanation = (
                f"Found all {total} required phrases. "
                "Note: phrase presence alone does not guarantee semantic correctness."
            )
        else:
            explanation = (
                f"Found {len(found)}/{total} required phrases; missing: {', '.join(missing)}. "
                "Note: phrase presence alone does not guarantee semantic correctness."
            )

        return ScorerResult(
            scorer_name=self.name,
            score=ratio,
            passed=passed,
            explanation=explanation,
            details={
                "found": found,
                "missing": missing,
                "total_required": total,
                "case_sensitive": case_sensitive,
            },
        )


def _normalize(text: str, *, case_sensitive: bool) -> str:
    collapsed = " ".join(text.split())
    return collapsed if case_sensitive else collapsed.lower()
