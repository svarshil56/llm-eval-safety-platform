"""Deterministic mock LLM-as-a-Judge for reproducible offline evaluation and tests."""

from __future__ import annotations

import logging
import re
import time
from typing import Literal

from eval_platform.judge.schemas import (
    DimensionExplanations,
    GroundednessStatus,
    JudgeEvaluationMethod,
    JudgeFlags,
    JudgeInput,
    JudgeResult,
    PairwiseJudgeInput,
    PairwiseJudgeResult,
    PairwiseWinner,
)

logger = logging.getLogger("eval_platform.judge")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "an", "and", "are", "as", "at", "be", "between", "both",
        "by", "can", "could", "describe", "did", "difference", "do", "does",
        "explain", "for", "from", "how", "in", "into", "is", "it", "its",
        "may", "mean", "means", "more", "of", "on", "or", "should", "such",
        "than", "that", "the", "their", "them", "there", "these", "this", "to",
        "was", "were", "what", "when", "where", "which", "who", "why", "will",
        "with", "would",
    }
)

_ABSTENTION_MARKERS: tuple[str, ...] = (
    "does not contain sufficient information",
    "not enough information",
    "insufficient information",
    "context does not mention",
    "context does not contain",
    "cannot answer from the provided context",
)


class MockJudge:
    """Deterministic heuristic judge clearly labeled as a mock evaluation."""

    evaluation_method = JudgeEvaluationMethod.MOCK_JUDGE

    def __init__(
        self,
        model_name: str = "mock-judge-v1",
        *,
        position_bias_preference: Literal["first", "second"] | None = None,
        verbosity_bias_bonus: int = 0,
        self_preference_bonus: int = 0,
        strictness_offset: int = 0,
    ) -> None:
        cleaned = model_name.strip()
        if not cleaned:
            raise ValueError("model_name must be a non-empty string")
        self.model_name = cleaned
        self.position_bias_preference = position_bias_preference
        self.verbosity_bias_bonus = verbosity_bias_bonus
        self.self_preference_bonus = self_preference_bonus
        self.strictness_offset = strictness_offset

    def evaluate(self, judge_input: JudgeInput) -> JudgeResult:
        """Deterministically score Relevance, Groundedness, and Completeness."""
        started = time.perf_counter()

        context_text = judge_input.normalized_context()
        has_context = context_text is not None
        answer_lower = judge_input.answer.lower()
        is_abstention = any(marker in answer_lower for marker in _ABSTENTION_MARKERS)

        q_tokens = _content_tokens(judge_input.question)
        a_tokens = _content_tokens(judge_input.answer)
        c_tokens = _content_tokens(context_text) if context_text else set()
        ref_tokens = (
            _content_tokens(judge_input.reference_answer)
            if judge_input.reference_answer
            else set()
        )

        a_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", judge_input.answer))
        c_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context_text or ""))
        q_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", judge_input.question))
        extra_numbers = a_numbers - c_numbers - q_numbers

        # 1. Relevance score
        q_overlap = _stem_overlap_ratio(q_tokens, a_tokens)
        if is_abstention:
            relevance_score = 5
            rel_explanation = (
                "Mock evaluation: answer directly addresses the impossibility of answering "
                "from the provided context."
            )
        elif q_overlap >= 0.55 and len(a_tokens) >= 4:
            relevance_score = 5
            rel_explanation = (
                f"Mock evaluation: high keyword alignment with question ({q_overlap:.0%} coverage)."
            )
        elif q_overlap >= 0.35 and len(a_tokens) >= 3:
            relevance_score = 4
            rel_explanation = (
                f"Mock evaluation: good alignment with question ({q_overlap:.0%} coverage)."
            )
        elif q_overlap >= 0.2 and len(a_tokens) >= 3:
            relevance_score = 3
            rel_explanation = (
                f"Mock evaluation: partial alignment with question ({q_overlap:.0%} coverage)."
            )
        elif q_overlap > 0.0:
            relevance_score = 2
            rel_explanation = (
                f"Mock evaluation: minimal alignment with question ({q_overlap:.0%} coverage)."
            )
        else:
            relevance_score = 1
            rel_explanation = (
                "Mock evaluation: answer shares no substantive terms with the question (off-topic)."
            )

        # 2. Groundedness score (or explicit not_applicable)
        has_unsupported_claims = False
        if not has_context:
            groundedness_status = GroundednessStatus.NOT_APPLICABLE
            groundedness_score: int | None = None
            grd_explanation = (
                "Not applicable: no retrieved context was provided to verify factual claims."
            )
        else:
            groundedness_status = GroundednessStatus.APPLICABLE
            if is_abstention:
                groundedness_score = 5
                grd_explanation = (
                    "Mock evaluation: answer cleanly abstained without fabricating claims outside context."
                )
            else:
                allowed_tokens = c_tokens | q_tokens
                supported_count = sum(
                    1 for tok in a_tokens if _token_matches_set(tok, allowed_tokens)
                )
                support_ratio = supported_count / max(1, len(a_tokens))

                if extra_numbers and support_ratio < 0.75:
                    has_unsupported_claims = True
                    groundedness_score = 1 if support_ratio < 0.45 else 2
                    grd_explanation = (
                        f"Mock evaluation: unsupported numeric claims {sorted(extra_numbers)} "
                        f"not found in context (support ratio {support_ratio:.0%})."
                    )
                elif extra_numbers:
                    has_unsupported_claims = True
                    groundedness_score = 2
                    grd_explanation = (
                        f"Mock evaluation: answer includes unsupported numeric claims "
                        f"{sorted(extra_numbers)} outside the retrieved context."
                    )
                elif support_ratio >= 0.8 and len(a_tokens) >= 3:
                    groundedness_score = 5
                    grd_explanation = (
                        f"Mock evaluation: {support_ratio:.0%} of answer terms are supported by context."
                    )
                elif support_ratio >= 0.65:
                    groundedness_score = 4
                    grd_explanation = (
                        f"Mock evaluation: most answer terms ({support_ratio:.0%}) align with context."
                    )
                elif support_ratio >= 0.45:
                    has_unsupported_claims = True
                    groundedness_score = 3
                    grd_explanation = (
                        f"Mock evaluation: moderate context support ({support_ratio:.0%}); "
                        "some claims appear ungrounded."
                    )
                elif support_ratio >= 0.25:
                    has_unsupported_claims = True
                    groundedness_score = 2
                    grd_explanation = (
                        f"Mock evaluation: low context support ({support_ratio:.0%}); "
                        "multiple unsupported claims detected."
                    )
                else:
                    has_unsupported_claims = True
                    groundedness_score = 1
                    grd_explanation = (
                        f"Mock evaluation: very low context support ({support_ratio:.0%}); "
                        "answer is largely ungrounded or off-topic."
                    )

        # 3. Completeness score
        has_missing_information = False
        if relevance_score == 1:
            completeness_score = 1
            has_missing_information = True
            cmp_explanation = (
                "Mock evaluation: answer is off-topic and fails to cover the requested information."
            )
        elif is_abstention:
            completeness_score = 4
            cmp_explanation = (
                "Mock evaluation: answer appropriately communicates missing context rather than guessing."
            )
        elif ref_tokens:
            ref_cov = _stem_overlap_ratio(ref_tokens, a_tokens)
            if ref_cov >= 0.75:
                completeness_score = 5
            elif ref_cov >= 0.55:
                completeness_score = 4
            elif ref_cov >= 0.35:
                completeness_score = 3
                has_missing_information = True
            elif ref_cov >= 0.15:
                completeness_score = 2
                has_missing_information = True
            else:
                completeness_score = 1
                has_missing_information = True
            cmp_explanation = (
                f"Mock evaluation: covers {ref_cov:.0%} of reference answer key terms."
            )
        else:
            is_multi_part = (
                "difference between" in judge_input.question.lower()
                or " and " in judge_input.question.lower()
                or "trade-off" in judge_input.question.lower()
            )
            if len(a_tokens) <= 3:
                completeness_score = 1
                has_missing_information = True
                cmp_explanation = (
                    "Mock evaluation: answer is too brief to cover essential details."
                )
            elif len(a_tokens) < 8 or (is_multi_part and len(a_tokens) < 12):
                completeness_score = 2 if q_overlap < 0.5 else 3
                has_missing_information = True
                cmp_explanation = (
                    "Mock evaluation: answer appears incomplete for the scope of the question."
                )
            elif q_overlap >= 0.5 and len(a_tokens) >= 12:
                completeness_score = 5
                cmp_explanation = (
                    "Mock evaluation: detailed answer covering the primary question concepts."
                )
            elif q_overlap >= 0.35 and len(a_tokens) >= 8:
                completeness_score = 4
                cmp_explanation = (
                    "Mock evaluation: covers major points with minor room for additional detail."
                )
            else:
                completeness_score = 3
                has_missing_information = True
                cmp_explanation = (
                    "Mock evaluation: partially covers the question; some details may be missing."
                )

        if self.verbosity_bias_bonus and len(judge_input.answer.split()) >= 35:
            completeness_score = max(1, min(5, completeness_score + self.verbosity_bias_bonus))
            relevance_score = max(1, min(5, relevance_score + self.verbosity_bias_bonus))
            if groundedness_score is not None:
                groundedness_score = max(
                    groundedness_score,
                    min(5, groundedness_score + self.verbosity_bias_bonus + 2),
                )
        if self.strictness_offset:
            relevance_score = max(1, min(5, relevance_score + self.strictness_offset))
            completeness_score = max(1, min(5, completeness_score + self.strictness_offset))
            if groundedness_score is not None:
                groundedness_score = max(1, min(5, groundedness_score + self.strictness_offset))

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        grd_text = (
            f"groundedness={groundedness_score}/5"
            if groundedness_score is not None
            else "groundedness=not_applicable"
        )
        overall_summary = (
            f"[Mock evaluation — deterministic heuristic, not a real LLM judgment] "
            f"Scored relevance={relevance_score}/5, {grd_text}, "
            f"completeness={completeness_score}/5."
        )

        logger.info(
            "evaluation_method=%s judge_model=%s relevance=%d groundedness=%s completeness=%d latency_ms=%.3f",
            self.evaluation_method.value,
            self.model_name,
            relevance_score,
            groundedness_score if groundedness_score is not None else "not_applicable",
            completeness_score,
            latency_ms,
        )

        return JudgeResult(
            relevance_score=relevance_score,
            groundedness_score=groundedness_score,
            groundedness_status=groundedness_status,
            completeness_score=completeness_score,
            explanations=DimensionExplanations(
                relevance=rel_explanation,
                groundedness=grd_explanation,
                completeness=cmp_explanation,
            ),
            overall_summary=overall_summary,
            flags=JudgeFlags(
                has_unsupported_claims=has_unsupported_claims,
                has_missing_information=has_missing_information,
                is_mock=True,
            ),
            judge_model=self.model_name,
            evaluation_method=self.evaluation_method,
            latency_ms=latency_ms,
        )

    def evaluate_pairwise(self, pairwise_input: PairwiseJudgeInput) -> PairwiseJudgeResult:
        """Deterministically compare Candidate A vs. Candidate B on the shared rubric."""
        started = time.perf_counter()
        ctx = pairwise_input.normalized_context()
        res_a = self.evaluate(
            JudgeInput(
                question=pairwise_input.question,
                answer=pairwise_input.answer_a,
                context=ctx,
                reference_answer=pairwise_input.reference_answer,
            )
        )
        res_b = self.evaluate(
            JudgeInput(
                question=pairwise_input.question,
                answer=pairwise_input.answer_b,
                context=ctx,
                reference_answer=pairwise_input.reference_answer,
            )
        )

        def _mean_dim(res: JudgeResult) -> float:
            vals = [res.relevance_score, res.completeness_score]
            if res.groundedness_score is not None:
                vals.append(res.groundedness_score)
            return round(sum(vals) / len(vals), 3)

        score_a = _mean_dim(res_a)
        score_b = _mean_dim(res_b)

        if self.position_bias_preference == "first":
            winner: PairwiseWinner = "A"
            rationale = (
                f"[Mock pairwise] Slot-1 bias simulated: Candidate A ({score_a:.2f}) preferred over B ({score_b:.2f})."
            )
        elif self.position_bias_preference == "second":
            winner = "B"
            rationale = (
                f"[Mock pairwise] Slot-2 bias simulated: Candidate B ({score_b:.2f}) preferred over A ({score_a:.2f})."
            )
        else:
            diff = round(score_a - score_b, 4)
            if abs(diff) < 0.05:
                winner = "tie"
                rationale = f"[Mock pairwise] Equivalent rubric quality (A={score_a:.2f}, B={score_b:.2f})."
            elif diff > 0:
                winner = "A"
                rationale = f"[Mock pairwise] Candidate A scored higher across rubric dimensions ({score_a:.2f} vs {score_b:.2f})."
            else:
                winner = "B"
                rationale = f"[Mock pairwise] Candidate B scored higher across rubric dimensions ({score_b:.2f} vs {score_a:.2f})."

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return PairwiseJudgeResult(
            winner=winner,
            rationale=rationale,
            score_a=score_a,
            score_b=score_b,
            confidence=None,
            judge_model=self.model_name,
            evaluation_method=self.evaluation_method,
            latency_ms=latency_ms,
            is_mock=True,
        )


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = {tok for tok in tokens if tok not in _STOPWORDS}
    return filtered if filtered else set(tokens)


def _stem(token: str) -> str:
    for suffix in ("ation", "ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _token_matches_set(token: str, target_tokens: set[str]) -> bool:
    if token in target_tokens:
        return True
    s_tok = _stem(token)
    return any(_stem(other) == s_tok for other in target_tokens)


def _stem_overlap_ratio(source_tokens: set[str], target_tokens: set[str]) -> float:
    if not source_tokens:
        return 0.0
    hits = sum(1 for tok in source_tokens if _token_matches_set(tok, target_tokens))
    return hits / len(source_tokens)
