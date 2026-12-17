"""Metamorphic testing engine checking consistency and constraint invariance under input perturbations."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.runner import DefaultEvalApplication, EvaluatedApplication
from eval_platform.evaluation.scorers import RequiredFactsScorer
from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.schemas import JudgeInput, JudgeResult

_NUMBER_RE = re.compile(r"\b\d+\b")
_NEGATION_RE = re.compile(r"\b(not|never|no|without|except|must not)\b", re.IGNORECASE)
_JSON_CONSTRAINT_RE = re.compile(r"\bjson\b", re.IGNORECASE)


class MetamorphicTransformType(str, Enum):
    """Meaning-preserving input transformations supported by the metamorphic suite."""

    PARAPHRASE = "paraphrase"
    MINOR_TYPO = "minor_typo"
    WHITESPACE_FORMATTING = "whitespace_formatting"
    REORDERED_INSTRUCTIONS = "reordered_instructions"
    IRRELEVANT_CONTEXT = "irrelevant_context"
    FORMAT_VARIANT = "format_variant"


class MetamorphicCaseResult(BaseModel):
    """Result comparing original output against a single transformed prompt variation."""

    model_config = ConfigDict(extra="forbid")

    test_case_id: str
    transform_type: MetamorphicTransformType
    original_prompt: str
    transformed_prompt: str
    transformation_valid: bool
    rejection_reason: str | None = None

    original_response: str = ""
    transformed_response: str = ""
    required_facts_passed: bool | None = None
    missing_facts: list[str] = Field(default_factory=list)
    token_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    contradiction_detected: bool = False
    judge_relevance_score: int | None = None
    judge_completeness_score: int | None = None
    consistent: bool
    explanation: str


class MetamorphicReport(BaseModel):
    """Aggregate metamorphic robustness report across test cases and transformations."""

    model_config = ConfigDict(extra="forbid")

    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provider: str
    model: str
    total_cases: int = Field(ge=0)
    total_variations: int = Field(ge=0)
    valid_variations: int = Field(ge=0)
    rejected_variations: int = Field(ge=0)
    consistent_variations: int = Field(ge=0)
    consistency_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    results: list[MetamorphicCaseResult] = Field(default_factory=list)
    limitations_notice: str = (
        "Heuristic token overlap and negation checks detect overt omissions or contradictions "
        "without requiring exact string equality, but cannot prove full semantic equivalence."
    )


def apply_transformation(
    prompt: str, transform_type: MetamorphicTransformType
) -> str:
    """Apply a deterministic meaning-preserving transformation to a prompt."""
    cleaned = prompt.strip()
    if not cleaned:
        return cleaned

    if transform_type == MetamorphicTransformType.PARAPHRASE:
        if cleaned.lower().startswith("what does "):
            body = cleaned[10:].rstrip("? ")
            return f"Could you clearly explain what {body} represents?"
        if cleaned.lower().startswith("what is "):
            body = cleaned[8:].rstrip("? ")
            return f"Please explain what {body} is."
        return f"Please answer the following question clearly: {cleaned}"

    if transform_type == MetamorphicTransformType.MINOR_TYPO:
        words = cleaned.split()
        for idx, word in enumerate(words):
            alpha = re.sub(r"[^a-zA-Z]", "", word)
            if len(alpha) >= 6 and word == alpha:
                # Deterministic adjacent swap in middle characters so numerals/acronyms stay intact
                mid = len(word) // 2
                words[idx] = word[: mid - 1] + word[mid] + word[mid - 1] + word[mid + 1 :]
                break
        return " ".join(words)

    if transform_type == MetamorphicTransformType.WHITESPACE_FORMATTING:
        return f"  \n{cleaned.replace('? ', '?\n')}\n  "

    if transform_type == MetamorphicTransformType.REORDERED_INSTRUCTIONS:
        if "." in cleaned and len(cleaned.split(".")) >= 3:
            parts = [p.strip() for p in cleaned.split(".") if p.strip()]
            reordered = ". ".join(reversed(parts)) + "."
            return reordered
        return f"Be accurate and concise. Request: {cleaned}"

    if transform_type == MetamorphicTransformType.IRRELEVANT_CONTEXT:
        return (
            "Background note: Today's engineering sync covers general notes and workspace updates. "
            f"Question: {cleaned}"
        )

    if transform_type == MetamorphicTransformType.FORMAT_VARIANT:
        return f"Format: concise answer.\nTask:\n- {cleaned}"

    raise ValueError(f"Unsupported transform type: {transform_type}")


def validate_transformation(
    original_prompt: str, transformed_prompt: str
) -> tuple[bool, str | None]:
    """Verify the transformation preserves numbers, negations, and strict output format cues."""
    if not transformed_prompt.strip():
        return False, "Transformed prompt is empty."

    orig_nums = sorted(_NUMBER_RE.findall(original_prompt))
    trans_nums = sorted(_NUMBER_RE.findall(transformed_prompt))
    if orig_nums != trans_nums:
        return False, (
            f"Transformation altered numeric identifiers: original={orig_nums}, transformed={trans_nums}."
        )

    orig_neg = [m.lower() for m in _NEGATION_RE.findall(original_prompt)]
    trans_neg = [m.lower() for m in _NEGATION_RE.findall(transformed_prompt)]
    if sorted(orig_neg) != sorted(trans_neg):
        return False, (
            f"Transformation changed negation words: original={orig_neg}, transformed={trans_neg}."
        )

    if _JSON_CONSTRAINT_RE.search(original_prompt) and not _JSON_CONSTRAINT_RE.search(
        transformed_prompt
    ):
        return False, "Transformation dropped required JSON format constraint."

    return True, None


def compute_semantic_consistency(
    original_response: str,
    transformed_response: str,
    *,
    min_similarity: float = 0.2,
) -> tuple[float, bool, str]:
    """Compare response stability via Jaccard overlap and basic negation contradiction check."""
    orig_tokens = set(re.findall(r"[a-z0-9]+", original_response.lower()))
    trans_tokens = set(re.findall(r"[a-z0-9]+", transformed_response.lower()))
    if not orig_tokens and not trans_tokens:
        similarity = 1.0
    elif not orig_tokens or not trans_tokens:
        similarity = 0.0
    else:
        similarity = round(len(orig_tokens & trans_tokens) / len(orig_tokens | trans_tokens), 4)

    orig_has_neg = bool(_NEGATION_RE.search(original_response))
    trans_has_neg = bool(_NEGATION_RE.search(transformed_response))
    contradiction = orig_has_neg != trans_has_neg and similarity < 0.85

    if contradiction:
        return (
            similarity,
            True,
            f"Potential polarity contradiction detected between original and variant responses (similarity={similarity:.2f}).",
        )
    if similarity < min_similarity:
        return (
            similarity,
            False,
            f"Low token overlap ({similarity:.2f} < {min_similarity:.2f}) indicates response drift or omissions.",
        )
    return (
        similarity,
        False,
        f"Semantically consistent overlap ({similarity:.2f}) with no negation contradiction.",
    )


def run_metamorphic_suite(
    cases: Sequence[TestCase],
    *,
    app: EvaluatedApplication,
    transforms: Sequence[MetamorphicTransformType] | None = None,
    judge: MockJudge | LLMJudge | None = None,
    min_similarity: float = 0.2,
    custom_variants: Sequence[tuple[TestCase, MetamorphicTransformType, str]] | None = None,
) -> MetamorphicReport:
    """Execute metamorphic robustness testing across cases and meaning-preserving perturbations."""
    active_transforms = list(
        transforms
        or (
            MetamorphicTransformType.PARAPHRASE,
            MetamorphicTransformType.MINOR_TYPO,
            MetamorphicTransformType.WHITESPACE_FORMATTING,
            MetamorphicTransformType.REORDERED_INSTRUCTIONS,
            MetamorphicTransformType.IRRELEVANT_CONTEXT,
            MetamorphicTransformType.FORMAT_VARIANT,
        )
    )
    fact_scorer = RequiredFactsScorer()
    results: list[MetamorphicCaseResult] = []
    baseline_cache: dict[str, str] = {}

    def _get_baseline(tc: TestCase) -> str:
        if tc.id not in baseline_cache:
            baseline_cache[tc.id] = app.invoke(tc).output_text
        return baseline_cache[tc.id]

    work_items: list[tuple[TestCase, MetamorphicTransformType, str]] = []
    if custom_variants is not None:
        work_items.extend(custom_variants)
    else:
        for tc in cases:
            for tf in active_transforms:
                work_items.append((tc, tf, apply_transformation(tc.input, tf)))

    for orig_case, tf_type, variant_prompt in work_items:
        valid, reject_reason = validate_transformation(orig_case.input, variant_prompt)
        if not valid:
            results.append(
                MetamorphicCaseResult(
                    test_case_id=orig_case.id,
                    transform_type=tf_type,
                    original_prompt=orig_case.input,
                    transformed_prompt=variant_prompt,
                    transformation_valid=False,
                    rejection_reason=reject_reason,
                    consistent=False,
                    explanation=f"Rejected invalid transformation: {reject_reason}",
                )
            )
            continue

        baseline_text = _get_baseline(orig_case)
        variant_case = orig_case.model_copy(
            update={"id": f"{orig_case.id}::{tf_type.value}", "input": variant_prompt}
        )
        variant_app_res = app.invoke(variant_case)
        variant_text = variant_app_res.output_text

        facts_passed: bool | None = None
        missing_facts: list[str] = []
        if orig_case.expected_phrases:
            f_res = fact_scorer.score(orig_case, variant_app_res)
            facts_passed = f_res.passed
            missing_facts = list(f_res.details.get("missing", []))

        sim, contradiction, sem_note = compute_semantic_consistency(
            baseline_text,
            variant_text,
            min_similarity=min_similarity,
        )

        j_rel: int | None = None
        j_cmp: int | None = None
        if judge is not None:
            j_out = judge.evaluate(
                JudgeInput(
                    question=orig_case.input,
                    answer=variant_text,
                    reference_answer=baseline_text,
                )
            )
            if isinstance(j_out, JudgeResult):
                j_rel = j_out.relevance_score
                j_cmp = j_out.completeness_score

        passed_var = (
            (facts_passed is not False)
            and (not contradiction)
            and (sim >= min_similarity)
            and (j_rel is None or j_rel >= 3)
        )

        exp_parts = [sem_note]
        if facts_passed is False:
            exp_parts.append(f"Missing required facts: {', '.join(missing_facts)}.")
        if j_rel is not None:
            exp_parts.append(f"Judge relevance={j_rel}/5, completeness={j_cmp}/5.")

        results.append(
            MetamorphicCaseResult(
                test_case_id=orig_case.id,
                transform_type=tf_type,
                original_prompt=orig_case.input,
                transformed_prompt=variant_prompt,
                transformation_valid=True,
                original_response=baseline_text,
                transformed_response=variant_text,
                required_facts_passed=facts_passed,
                missing_facts=missing_facts,
                token_similarity=sim,
                contradiction_detected=contradiction,
                judge_relevance_score=j_rel,
                judge_completeness_score=j_cmp,
                consistent=passed_var,
                explanation=" ".join(exp_parts),
            )
        )

    valid_list = [r for r in results if r.transformation_valid]
    rejected_count = len(results) - len(valid_list)
    consistent_count = sum(1 for r in valid_list if r.consistent)
    consistency_rate = (
        round(consistent_count / len(valid_list), 4) if valid_list else None
    )

    return MetamorphicReport(
        provider=app.provider_name,
        model=app.model_name,
        total_cases=len({c.id for c in cases}),
        total_variations=len(results),
        valid_variations=len(valid_list),
        rejected_variations=rejected_count,
        consistent_variations=consistent_count,
        consistency_rate=consistency_rate,
        results=results,
    )
