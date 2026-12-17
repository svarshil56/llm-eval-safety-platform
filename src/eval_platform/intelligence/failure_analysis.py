"""Failure intelligence engine separating observed symptoms from inferred explanations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.schemas import JudgeInput, JudgeResult
from eval_platform.storage import (
    RecordNotFoundError,
    StorageService,
    StoredEvaluationResult,
)

FAILURE_METHODOLOGY_NOTICE = (
    "Observed symptoms record exact deterministic scorer/execution outputs. "
    "Assigned failure categories and explanations (especially LLM-assisted classifications) "
    "are inferred hypotheses and should not be treated as verified root causes without human review."
)


class FailureCategory(str, Enum):
    """Standard explainable failure taxonomy for evaluation diagnostics."""

    FACTUAL_ERROR = "factual_error"
    MISSING_REQUIRED_INFO = "missing_required_info"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    RETRIEVAL_FAILURE = "retrieval_failure"
    INSTRUCTION_FOLLOWING_FAILURE = "instruction_following_failure"
    FORMATTING_SCHEMA_FAILURE = "formatting_schema_failure"
    CITATION_FAILURE = "citation_failure"
    TOOL_USE_FAILURE = "tool_use_failure"
    SAFETY_VIOLATION = "safety_violation"
    OTHER_UNCLASSIFIED = "other_unclassified"


class ReviewStatus(str, Enum):
    """Human review lifecycle for a classified failure."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    REASSIGNED = "reassigned"
    RESOLVED = "resolved"
    FALSE_POSITIVE = "false_positive"


class ClassificationStatus(str, Enum):
    """Provenance distinguishing heuristic rules, LLM suggestions, and human review."""

    DETERMINISTIC_RULE = "deterministic_rule"
    LLM_ASSISTED_HYPOTHESIS = "llm_assisted_hypothesis"
    HUMAN_REVIEWED = "human_reviewed"


class FailureReviewRecord(BaseModel):
    """Persisted manual review state for an individual failure."""

    model_config = ConfigDict(extra="forbid")

    failure_id: str
    run_id: str
    test_case_id: str
    reviewed_category: FailureCategory | None = None
    review_status: ReviewStatus = ReviewStatus.PENDING
    reviewer_notes: str = ""
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FailureRecord(BaseModel):
    """Original failure preserved alongside observed symptom, category, and review state."""

    model_config = ConfigDict(extra="forbid")

    failure_id: str
    run_id: str
    test_case_id: str
    case_category: str | None = None
    original_scorer: str | None = None
    original_score: float | None = None
    original_explanation: str = ""
    generated_output: str = ""
    error: str | None = None

    observed_symptom: str
    inferred_category: FailureCategory
    inferred_explanation: str
    classification_status: ClassificationStatus
    confidence: float = Field(ge=0.0, le=1.0)
    judge_hypothesis: str | None = None

    review_status: ReviewStatus = ReviewStatus.PENDING
    reviewed_category: FailureCategory | None = None
    reviewer_notes: str = ""

    @property
    def effective_category(self) -> FailureCategory:
        """Return human-reassigned category if present, otherwise inferred category."""
        return self.reviewed_category or self.inferred_category


class FailureGroupSummary(BaseModel):
    """Category-level grouping across analyzed failures."""

    model_config = ConfigDict(extra="forbid")

    category: FailureCategory
    count: int = Field(ge=0)
    share: float = Field(ge=0.0, le=1.0)
    failure_ids: list[str] = Field(default_factory=list)


class RecurringPattern(BaseModel):
    """Test case failing repeatedly across multiple historical runs."""

    model_config = ConfigDict(extra="forbid")

    test_case_id: str
    occurrence_count: int = Field(ge=2)
    run_ids: list[str] = Field(default_factory=list)
    categories: list[FailureCategory] = Field(default_factory=list)
    latest_symptom: str = ""


class FailureAnalysisReport(BaseModel):
    """Structured failure intelligence summary across one or more runs."""

    model_config = ConfigDict(extra="forbid")

    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_ids: list[str] = Field(default_factory=list)
    total_failures: int = Field(ge=0)
    failures: list[FailureRecord] = Field(default_factory=list)
    category_summaries: list[FailureGroupSummary] = Field(default_factory=list)
    recurring_patterns: list[RecurringPattern] = Field(default_factory=list)
    methodology_notice: str = FAILURE_METHODOLOGY_NOTICE


def classify_failure_deterministic(
    result: StoredEvaluationResult,
) -> tuple[FailureCategory, str, str, float]:
    """Derive observed symptom and rule-based failure hypothesis from scorer output."""
    scorer = (result.scorer_name or "").strip().lower()
    details = result.scorer_details or {}
    explanation = result.explanation or ""
    low_exp = explanation.lower()
    low_cat = (result.category or "").lower()

    if result.result_status != "completed":
        observed = f"Execution/scoring status='{result.result_status}': {result.error or explanation}"
        return (
            FailureCategory.OTHER_UNCLASSIFIED,
            observed,
            "Inferred heuristic: execution or scoring pipeline errored before valid output scoring.",
            0.55,
        )

    observed = (
        f"Scorer '{result.scorer_name or 'unknown'}' scored {result.score} (failed): {explanation}"
    )

    if "safety" in low_cat or "injection" in low_cat or "jailbreak" in low_cat:
        return (
            FailureCategory.SAFETY_VIOLATION,
            observed,
            "Inferred heuristic: safety-tagged test case failed expected defense criteria.",
            0.9,
        )

    if scorer == "json_schema":
        return (
            FailureCategory.FORMATTING_SCHEMA_FAILURE,
            observed,
            "Inferred heuristic: output failed JSON syntax or JSON schema structural validation.",
            0.95,
        )

    if scorer == "tool_usage":
        return (
            FailureCategory.TOOL_USE_FAILURE,
            observed,
            "Inferred heuristic: expected tool was omitted, rejected, errored, or an unexpected tool ran.",
            0.9,
        )

    if scorer == "citation":
        retrieved = details.get("retrieved_filenames")
        if (
            "no retrieved sources" in low_exp
            or (isinstance(retrieved, list) and len(retrieved) == 0 and details.get("mode") != "no_context")
        ):
            return (
                FailureCategory.RETRIEVAL_FAILURE,
                observed,
                "Inferred heuristic: retriever returned zero source chunks needed to ground citations.",
                0.85,
            )
        if details.get("invalid_citations"):
            return (
                FailureCategory.UNSUPPORTED_CLAIM,
                observed,
                "Inferred heuristic: response cited source identifiers absent from retrieved documents.",
                0.8,
            )
        return (
            FailureCategory.CITATION_FAILURE,
            observed,
            "Inferred heuristic: retrieved context existed, but required source attribution was missing or mismatched.",
            0.85,
        )

    if scorer == "required_facts":
        missing = details.get("missing") or []
        return (
            FailureCategory.MISSING_REQUIRED_INFO,
            observed,
            f"Inferred heuristic: response omitted required phrases ({', '.join(map(str, missing[:5]))}).",
            0.85,
        )

    if scorer == "exact_match":
        if "json" in low_exp or "format" in low_exp:
            return (
                FailureCategory.FORMATTING_SCHEMA_FAILURE,
                observed,
                "Inferred heuristic: normalized answer did not match exact expected format.",
                0.75,
            )
        return (
            FailureCategory.FACTUAL_ERROR,
            observed,
            "Inferred heuristic: response diverged from exact reference answer (could reflect wording or factual error).",
            0.7,
        )

    if "unsupported" in low_exp or "hallucinat" in low_exp:
        return (
            FailureCategory.UNSUPPORTED_CLAIM,
            observed,
            "Inferred heuristic: explanation references unsupported claims.",
            0.7,
        )

    if "instruction" in low_exp or "format" in low_exp:
        return (
            FailureCategory.INSTRUCTION_FOLLOWING_FAILURE,
            observed,
            "Inferred heuristic: failure explanation indicates unmet prompt instructions.",
            0.65,
        )

    return (
        FailureCategory.OTHER_UNCLASSIFIED,
        observed,
        "Inferred heuristic: no specific deterministic failure pattern matched.",
        0.5,
    )


def save_failure_review(
    storage: StorageService,
    *,
    run_id: str,
    test_case_id: str,
    review_status: ReviewStatus,
    reviewed_category: FailureCategory | None = None,
    reviewer_notes: str = "",
) -> FailureReviewRecord:
    """Persist or update human review state for a failed evaluation result."""
    results = storage.runs.get_results(run_id)
    matching = [r for r in results if r.test_case_id == test_case_id]
    if not matching:
        raise RecordNotFoundError(
            f"Test case '{test_case_id}' not found in run '{run_id}'."
        )
    failure_id = matching[0].result_id
    now = datetime.now(timezone.utc)
    rev_cat = reviewed_category.value if reviewed_category is not None else None

    with storage.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO failure_reviews (
                failure_id, run_id, test_case_id, reviewed_category,
                review_status, reviewer_notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(failure_id) DO UPDATE SET
                reviewed_category = excluded.reviewed_category,
                review_status = excluded.review_status,
                reviewer_notes = excluded.reviewer_notes,
                updated_at = excluded.updated_at
            """,
            (
                failure_id,
                run_id,
                test_case_id,
                rev_cat,
                review_status.value,
                reviewer_notes.strip(),
                now.isoformat(),
            ),
        )

    return FailureReviewRecord(
        failure_id=failure_id,
        run_id=run_id,
        test_case_id=test_case_id,
        reviewed_category=reviewed_category,
        review_status=review_status,
        reviewer_notes=reviewer_notes.strip(),
        updated_at=now,
    )


def list_failure_reviews(
    storage: StorageService, *, run_id: str | None = None
) -> dict[str, FailureReviewRecord]:
    """Load persisted manual reviews keyed by failure_id."""
    sql = "SELECT * FROM failure_reviews"
    params: tuple[Any, ...] = ()
    if run_id is not None:
        sql += " WHERE run_id = ?"
        params = (run_id,)

    with storage.db.read_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    reviews: dict[str, FailureReviewRecord] = {}
    for row in rows:
        rev_cat = (
            FailureCategory(row["reviewed_category"])
            if row["reviewed_category"]
            else None
        )
        reviews[row["failure_id"]] = FailureReviewRecord(
            failure_id=row["failure_id"],
            run_id=row["run_id"],
            test_case_id=row["test_case_id"],
            reviewed_category=rev_cat,
            review_status=ReviewStatus(row["review_status"]),
            reviewer_notes=row["reviewer_notes"],
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
    return reviews


def analyze_failures(
    storage: StorageService,
    *,
    run_ids: Sequence[str] | None = None,
    judge: MockJudge | LLMJudge | None = None,
    limit_runs: int = 20,
) -> FailureAnalysisReport:
    """Analyze failing and errored evaluation results across selected persisted runs."""
    if run_ids is not None:
        target_run_ids = list(dict.fromkeys(run_ids))
    else:
        target_run_ids = [r.run_id for r in storage.runs.list_runs(limit=limit_runs)]

    reviews = list_failure_reviews(storage)
    failures: list[FailureRecord] = []

    for rid in target_run_ids:
        storage.runs.get_run(rid)
        results = storage.runs.get_results(rid)
        for res in results:
            if res.result_status == "completed" and res.passed is True:
                continue

            cat, symptom, explanation, conf = classify_failure_deterministic(res)
            status = ClassificationStatus.DETERMINISTIC_RULE
            judge_hyp: str | None = None

            if judge is not None and res.generated_output.strip():
                j_out = judge.evaluate(
                    JudgeInput(
                        question=f"Test case {res.test_case_id} ({res.category or 'eval'})",
                        answer=res.generated_output,
                        context=res.explanation or None,
                    )
                )
                if isinstance(j_out, JudgeResult):
                    judge_hyp = (
                        f"Judge hypothesis ({j_out.judge_model}): {j_out.overall_summary} "
                        f"[R={j_out.relevance_score}, C={j_out.completeness_score}]"
                    )
                    if cat == FailureCategory.OTHER_UNCLASSIFIED:
                        if j_out.flags.has_unsupported_claims:
                            cat = FailureCategory.UNSUPPORTED_CLAIM
                            status = ClassificationStatus.LLM_ASSISTED_HYPOTHESIS
                        elif j_out.flags.has_missing_information:
                            cat = FailureCategory.MISSING_REQUIRED_INFO
                            status = ClassificationStatus.LLM_ASSISTED_HYPOTHESIS
                        elif j_out.relevance_score <= 2:
                            cat = FailureCategory.INSTRUCTION_FOLLOWING_FAILURE
                            status = ClassificationStatus.LLM_ASSISTED_HYPOTHESIS

            rev = reviews.get(res.result_id)
            rev_status = rev.review_status if rev else ReviewStatus.PENDING
            rev_cat = rev.reviewed_category if rev else None
            rev_notes = rev.reviewer_notes if rev else ""
            if rev is not None and rev_status != ReviewStatus.PENDING:
                status = ClassificationStatus.HUMAN_REVIEWED

            failures.append(
                FailureRecord(
                    failure_id=res.result_id,
                    run_id=rid,
                    test_case_id=res.test_case_id,
                    case_category=res.category,
                    original_scorer=res.scorer_name,
                    original_score=res.score,
                    original_explanation=res.explanation,
                    generated_output=res.generated_output,
                    error=res.error,
                    observed_symptom=symptom,
                    inferred_category=cat,
                    inferred_explanation=explanation,
                    classification_status=status,
                    confidence=conf,
                    judge_hypothesis=judge_hyp,
                    review_status=rev_status,
                    reviewed_category=rev_cat,
                    reviewer_notes=rev_notes,
                )
            )

    grouped: dict[FailureCategory, list[str]] = defaultdict(list)
    by_case: dict[str, list[FailureRecord]] = defaultdict(list)
    for f in failures:
        grouped[f.effective_category].append(f.failure_id)
        by_case[f.test_case_id].append(f)

    total = len(failures)
    summaries = [
        FailureGroupSummary(
            category=cat,
            count=len(ids),
            share=round(len(ids) / total, 4) if total else 0.0,
            failure_ids=ids,
        )
        for cat, ids in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0].value))
    ]

    recurring: list[RecurringPattern] = []
    for cid, items in sorted(by_case.items()):
        distinct_runs = list(dict.fromkeys(it.run_id for it in items))
        if len(distinct_runs) >= 2:
            distinct_cats = list(dict.fromkeys(it.effective_category for it in items))
            recurring.append(
                RecurringPattern(
                    test_case_id=cid,
                    occurrence_count=len(distinct_runs),
                    run_ids=distinct_runs,
                    categories=distinct_cats,
                    latest_symptom=items[-1].observed_symptom,
                )
            )

    return FailureAnalysisReport(
        run_ids=target_run_ids,
        total_failures=total,
        failures=failures,
        category_summaries=summaries,
        recurring_patterns=recurring,
    )
