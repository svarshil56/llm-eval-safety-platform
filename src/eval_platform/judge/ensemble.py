"""Multi-judge ensemble runner with inter-judge spread and disagreement flagging."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import mean

from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.schemas import (
    EnsembleJudgeResult,
    JudgeFailure,
    JudgeInput,
    JudgeResult,
)


class EnsembleJudge:
    """Evaluate one JudgeInput across multiple independent judges and flag divergence."""

    def __init__(
        self,
        judges: Sequence[MockJudge | LLMJudge],
        *,
        disagreement_threshold: int = 2,
    ) -> None:
        if len(judges) < 2:
            raise ValueError("EnsembleJudge requires at least 2 judge instances.")
        if disagreement_threshold < 1:
            raise ValueError("disagreement_threshold must be >= 1.")
        self.judges = list(judges)
        self.disagreement_threshold = disagreement_threshold

    def evaluate(self, judge_input: JudgeInput) -> EnsembleJudgeResult:
        """Run every configured judge and compute means, spreads, and disagreement flags."""
        outcomes: list[JudgeResult | JudgeFailure] = [
            judge.evaluate(judge_input) for judge in self.judges
        ]
        ok_results = [o for o in outcomes if isinstance(o, JudgeResult)]
        failed_count = len(outcomes) - len(ok_results)

        rel_vals = [r.relevance_score for r in ok_results]
        grd_vals = [r.groundedness_score for r in ok_results if r.groundedness_score is not None]
        cmp_vals = [r.completeness_score for r in ok_results]

        rel_spread = (max(rel_vals) - min(rel_vals)) if len(rel_vals) >= 2 else None
        grd_spread = (max(grd_vals) - min(grd_vals)) if len(grd_vals) >= 2 else None
        cmp_spread = (max(cmp_vals) - min(cmp_vals)) if len(cmp_vals) >= 2 else None

        reasons: list[str] = []
        if failed_count > 0:
            reasons.append(f"{failed_count} of {len(outcomes)} judge(s) returned a failure outcome.")
        for dim_name, spread in (
            ("relevance", rel_spread),
            ("groundedness", grd_spread),
            ("completeness", cmp_spread),
        ):
            if spread is not None and spread >= self.disagreement_threshold:
                reasons.append(
                    f"{dim_name.title()} spread is {spread} points (>= threshold {self.disagreement_threshold})."
                )

        return EnsembleJudgeResult(
            question=judge_input.question,
            judges_count=len(outcomes),
            successful_judges=len(ok_results),
            failed_judges=failed_count,
            disagreement_threshold=self.disagreement_threshold,
            has_disagreement=bool(reasons),
            disagreement_reasons=reasons,
            relevance_mean=round(mean(rel_vals), 3) if rel_vals else None,
            groundedness_mean=round(mean(grd_vals), 3) if grd_vals else None,
            completeness_mean=round(mean(cmp_vals), 3) if cmp_vals else None,
            relevance_spread=rel_spread,
            groundedness_spread=grd_spread,
            completeness_spread=cmp_spread,
            individual_results=outcomes,
        )
