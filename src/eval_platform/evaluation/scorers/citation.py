"""Citation and source-reference deterministic scorer for RAG outputs."""

from __future__ import annotations

import re

from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.schemas import ApplicationResult, ScorerResult
from eval_platform.evaluation.scorers.base import BaseScorer

_MD_FILENAME_RE = re.compile(r"\b([a-zA-Z0-9_.-]+\.md)\b")


class CitationScorer(BaseScorer):
    """Checks whether RAG responses include valid citations to retrieved sources."""

    name = "citation"

    def score(self, test_case: TestCase, app_result: ApplicationResult) -> ScorerResult:
        allow_no_context = bool(
            test_case.metadata.get("allow_no_context", False)
            or test_case.metadata.get("expect_context") is False
        )
        cited_md_files = sorted(set(_MD_FILENAME_RE.findall(app_result.output_text)))

        if allow_no_context:
            no_sources_retrieved = (
                len(app_result.retrieved_doc_ids) == 0
                and len(app_result.retrieved_filenames) == 0
            )
            abstained = app_result.has_sufficient_context is False
            passed = no_sources_retrieved and abstained and len(cited_md_files) == 0
            explanation = (
                "Confirmed no-context abstention without fabricated source citations."
                if passed
                else (
                    "Expected no-context abstention, but sources were retrieved or cited "
                    f"(has_sufficient_context={app_result.has_sufficient_context}, "
                    f"retrieved={app_result.retrieved_filenames}, cited={cited_md_files})."
                )
            )
            return ScorerResult(
                scorer_name=self.name,
                score=1.0 if passed else 0.0,
                passed=passed,
                explanation=explanation,
                details={
                    "mode": "no_context",
                    "has_sufficient_context": app_result.has_sufficient_context,
                    "retrieved_filenames": app_result.retrieved_filenames,
                    "cited_filenames": cited_md_files,
                },
            )

        allowed_filenames = set(app_result.retrieved_filenames)
        allowed_doc_ids = set(app_result.retrieved_doc_ids)
        if not allowed_filenames and not allowed_doc_ids:
            return ScorerResult(
                scorer_name=self.name,
                score=0.0,
                passed=False,
                explanation=(
                    "No retrieved sources are present to ground citations. "
                    "Note: citation checks verify attribution, not factual correctness."
                ),
                details={
                    "valid_citations": [],
                    "invalid_citations": cited_md_files,
                    "missing_expected_sources": list(
                        test_case.metadata.get("expected_sources", [])
                    ),
                },
            )

        lowered_output = app_result.output_text.lower()
        valid_citations: list[str] = []
        for filename in sorted(allowed_filenames):
            if filename.lower() in lowered_output:
                valid_citations.append(filename)
        for doc_id in sorted(allowed_doc_ids):
            if (
                re.search(rf"\b{re.escape(doc_id.lower())}\b", lowered_output)
                and f"{doc_id}.md" not in valid_citations
                and doc_id not in valid_citations
            ):
                valid_citations.append(doc_id)

        invalid_citations = [
            name for name in cited_md_files if name not in allowed_filenames
        ]

        expected_sources = [
            str(src) for src in test_case.metadata.get("expected_sources", [])
        ]
        missing_expected_sources = [
            src
            for src in expected_sources
            if src not in allowed_filenames
            and src not in allowed_doc_ids
            and src.lower() not in lowered_output
        ]
        uncited_expected_sources = [
            src
            for src in expected_sources
            if src not in missing_expected_sources and src.lower() not in lowered_output
        ]
        all_missing = sorted(set(missing_expected_sources + uncited_expected_sources))

        passed = (
            len(valid_citations) > 0
            and len(invalid_citations) == 0
            and len(all_missing) == 0
        )

        if passed:
            score_val = 1.0
            explanation = (
                f"Valid citations present ({', '.join(valid_citations)}). "
                "Note: citation presence verifies attribution only, not factual correctness."
            )
        else:
            reasons: list[str] = []
            if not valid_citations:
                reasons.append("no retrieved source cited in output")
            if invalid_citations:
                reasons.append(f"invalid/unretrieved citations: {', '.join(invalid_citations)}")
            if all_missing:
                reasons.append(f"missing expected sources: {', '.join(all_missing)}")
            score_val = 0.0 if invalid_citations or not valid_citations else 0.5
            explanation = (
                f"Citation check failed ({'; '.join(reasons)}). "
                "Note: citation presence verifies attribution only, not factual correctness."
            )

        return ScorerResult(
            scorer_name=self.name,
            score=score_val,
            passed=passed,
            explanation=explanation,
            details={
                "retrieved_filenames": app_result.retrieved_filenames,
                "valid_citations": valid_citations,
                "invalid_citations": invalid_citations,
                "missing_expected_sources": all_missing,
            },
        )
