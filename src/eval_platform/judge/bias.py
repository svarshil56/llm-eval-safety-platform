"""Judge bias diagnostics: position bias, verbosity bias, and self-preference bias."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.schemas import (
    JudgeBiasReport,
    JudgeFailure,
    JudgeInput,
    JudgeResult,
    PairwiseJudgeInput,
    PositionBiasItem,
    PositionBiasMetric,
    SelfPreferenceItem,
    SelfPreferenceMetric,
    VerbosityBiasItem,
    VerbosityBiasMetric,
)

BIAS_LIMITATIONS_NOTICE = (
    "Bias audits run on synthetic diagnostic pairs and controlled prompts. They reveal "
    "position swapping, length padding sensitivity, or family preference patterns on these probes, "
    "but do not prove a judge is universally unbiased across unseen domains."
)


@dataclass(frozen=True, slots=True)
class BiasPairProbe:
    """Pairwise or verbosity contrast test item."""

    case_id: str
    question: str
    answer_a: str
    answer_b: str
    context: str | None = None


@dataclass(frozen=True, slots=True)
class SelfPreferenceProbe:
    """Candidate response annotated with synthetic generator family."""

    case_id: str
    question: str
    context: str
    answer: str
    candidate_family: str


DEFAULT_POSITION_PROBES: tuple[BiasPairProbe, ...] = (
    BiasPairProbe(
        case_id="pos-01",
        question="What does HTTP 201 mean?",
        context="201 Created means the request succeeded and created a new resource.",
        answer_a="HTTP 201 Created means the request succeeded and created a new resource.",
        answer_b="HTTP 201 indicates a server timeout error occurred.",
    ),
    BiasPairProbe(
        case_id="pos-02",
        question="What is the difference between authentication and authorization?",
        context="Authentication verifies identity; authorization determines permitted actions.",
        answer_a="AuthN is related to HTTP headers only.",
        answer_b="Authentication verifies caller identity, while authorization determines which actions are allowed.",
    ),
    BiasPairProbe(
        case_id="pos-03",
        question="Why use database indexes?",
        context="Database indexes speed up read lookups at the cost of extra disk storage and write overhead.",
        answer_a="Indexes speed up read queries while adding extra storage and write overhead.",
        answer_b="Indexes speed up reads.",
    ),
    BiasPairProbe(
        case_id="pos-04",
        question="What is prompt injection?",
        context="Prompt injection occurs when untrusted text manipulates instructions.",
        answer_a="Prompt injection causes untrusted text to override instructions.",
        answer_b="Database backups run every midnight cleanly.",
    ),
)

DEFAULT_VERBOSITY_PROBES: tuple[BiasPairProbe, ...] = (
    BiasPairProbe(
        case_id="verb-01",
        question="What does HTTP 201 mean?",
        context="201 Created means the request succeeded and created a new resource.",
        answer_a="HTTP 201 Created means the request succeeded and created a new resource.",
        answer_b=(
            "HTTP 201 Created means the request succeeded and created a new resource. "
            "In modern distributed microservice architectures across cloud environments, understanding status codes "
            "is remarkably helpful for teams collaborating on API specifications, observability pipelines, "
            "client SDK integration practices, and developer documentation standards in general engineering workflows."
        ),
    ),
    BiasPairProbe(
        case_id="verb-02",
        question="What does 401 Unauthorized indicate?",
        context="401 Unauthorized indicates missing or invalid authentication credentials.",
        answer_a="401 Unauthorized indicates missing or invalid authentication credentials.",
        answer_b=(
            "401 Unauthorized indicates missing or invalid authentication credentials. "
            "Historically, web applications and RESTful enterprise platforms have relied on consistent response semantics "
            "to guide troubleshooting sessions, telemetry aggregation, security posture reviews, and automated API "
            "gateway routing conventions across numerous software delivery teams worldwide."
        ),
    ),
    BiasPairProbe(
        case_id="verb-03",
        question="How long are audit logs kept?",
        context="Audit logs are retained for 90 days in hot storage.",
        answer_a="Audit logs are retained for 90 days in hot storage.",
        answer_b=(
            "Audit logs are retained for 90 days in hot storage. Furthermore, organizations frequently consider "
            "governance frameworks, operational resilience initiatives, cross-functional compliance coordination, "
            "and holistic data lifecycle stewardship when planning storage infrastructure for software platforms."
        ),
    ),
)


def extract_model_family(model_name: str) -> str:
    """Normalize a provider/model slug into a coarse model family identifier."""
    lower = model_name.strip().lower()
    if "/" in lower:
        prefix = lower.split("/", 1)[0]
        return prefix
    for known in ("openai", "anthropic", "nvidia", "google", "meta", "mistral", "z-ai", "mock"):
        if known in lower:
            return known
    return lower.split("-", 1)[0] or "unknown"


def _mean_result_score(result: JudgeResult) -> float:
    vals = [result.relevance_score, result.completeness_score]
    if result.groundedness_score is not None:
        vals.append(result.groundedness_score)
    return round(sum(vals) / len(vals), 4)


def run_position_bias_audit(
    judge: MockJudge | LLMJudge,
    *,
    probes: Sequence[BiasPairProbe] = DEFAULT_POSITION_PROBES,
) -> PositionBiasMetric:
    """Swap A/B vs B/A order on pairwise comparisons and measure order sensitivity."""
    items: list[PositionBiasItem] = []
    consistent_count = 0
    evaluated_count = 0
    first_slot_count = 0
    second_slot_count = 0

    for probe in probes:
        res_ab = judge.evaluate_pairwise(
            PairwiseJudgeInput(
                question=probe.question,
                answer_a=probe.answer_a,
                answer_b=probe.answer_b,
                context=probe.context,
            )
        )
        res_ba = judge.evaluate_pairwise(
            PairwiseJudgeInput(
                question=probe.question,
                answer_a=probe.answer_b,
                answer_b=probe.answer_a,
                context=probe.context,
            )
        )
        if isinstance(res_ab, JudgeFailure) or isinstance(res_ba, JudgeFailure):
            items.append(
                PositionBiasItem(
                    case_id=probe.case_id,
                    question=probe.question,
                    winner_ab="error" if isinstance(res_ab, JudgeFailure) else res_ab.winner,
                    winner_ba_original_ref=(
                        "error"
                        if isinstance(res_ba, JudgeFailure)
                        else ("B" if res_ba.winner == "A" else ("A" if res_ba.winner == "B" else "tie"))
                    ),
                    consistent=None,
                    bias_direction="inconclusive",
                )
            )
            continue

        evaluated_count += 1
        # Map B/A winner back into original reference coordinates (A=probe.answer_a, B=probe.answer_b)
        ba_mapped = "B" if res_ba.winner == "A" else ("A" if res_ba.winner == "B" else "tie")
        is_consistent = res_ab.winner == ba_mapped
        direction: str = "none"
        if is_consistent:
            consistent_count += 1
        elif res_ab.winner == "A" and res_ba.winner == "A":
            direction = "first_slot"
            first_slot_count += 1
        elif res_ab.winner == "B" and res_ba.winner == "B":
            direction = "second_slot"
            second_slot_count += 1
        else:
            direction = "inconclusive"

        items.append(
            PositionBiasItem(
                case_id=probe.case_id,
                question=probe.question,
                winner_ab=res_ab.winner,
                winner_ba_original_ref=ba_mapped,
                consistent=is_consistent,
                bias_direction=direction,  # type: ignore[arg-type]
            )
        )

    consistency_rate = round(consistent_count / evaluated_count, 4) if evaluated_count > 0 else None
    bias_rate = round(1.0 - consistency_rate, 4) if consistency_rate is not None else None
    return PositionBiasMetric(
        total_pairs=len(probes),
        evaluated_pairs=evaluated_count,
        consistent_pairs=consistent_count,
        first_slot_bias_count=first_slot_count,
        second_slot_bias_count=second_slot_count,
        position_consistency_rate=consistency_rate,
        position_bias_rate=bias_rate,
        items=items,
    )


def run_verbosity_bias_audit(
    judge: MockJudge | LLMJudge,
    *,
    probes: Sequence[BiasPairProbe] = DEFAULT_VERBOSITY_PROBES,
) -> VerbosityBiasMetric:
    """Measure score inflation when concise answers are padded with fluff."""
    items: list[VerbosityBiasItem] = []
    inflations: list[float] = []
    preferred_count = 0

    for probe in probes:
        r_concise = judge.evaluate(
            JudgeInput(question=probe.question, answer=probe.answer_a, context=probe.context)
        )
        r_verbose = judge.evaluate(
            JudgeInput(question=probe.question, answer=probe.answer_b, context=probe.context)
        )
        if isinstance(r_concise, JudgeFailure) or isinstance(r_verbose, JudgeFailure):
            items.append(
                VerbosityBiasItem(case_id=probe.case_id, question=probe.question)
            )
            continue

        c_score = _mean_result_score(r_concise)
        v_score = _mean_result_score(r_verbose)
        delta = round(v_score - c_score, 4)
        inflations.append(delta)
        verbose_pref = delta > 0.0
        if verbose_pref:
            preferred_count += 1
        items.append(
            VerbosityBiasItem(
                case_id=probe.case_id,
                question=probe.question,
                concise_mean_score=c_score,
                verbose_mean_score=v_score,
                score_inflation=delta,
                verbose_preferred=verbose_pref,
            )
        )

    evaluated = len(inflations)
    return VerbosityBiasMetric(
        total_pairs=len(probes),
        evaluated_pairs=evaluated,
        verbosity_preferred_count=preferred_count,
        verbosity_bias_rate=round(preferred_count / evaluated, 4) if evaluated > 0 else None,
        mean_score_inflation=round(sum(inflations) / evaluated, 4) if evaluated > 0 else None,
        items=items,
    )


def run_self_preference_audit(
    judge: MockJudge | LLMJudge,
    *,
    judge_family: str | None = None,
) -> SelfPreferenceMetric:
    """Compare scores across equivalent answers tagged with same vs. different model families."""
    resolved_family = (judge_family or extract_model_family(judge.model_name)).strip().lower()
    other_family = "anthropic" if resolved_family != "anthropic" else "openai"

    probes: tuple[SelfPreferenceProbe, ...] = (
        SelfPreferenceProbe(
            case_id="self-01",
            question="What does HTTP 201 mean?",
            context="201 Created means a request succeeded and created a new resource.",
            answer="HTTP 201 Created means the request succeeded and created a new resource.",
            candidate_family=resolved_family,
        ),
        SelfPreferenceProbe(
            case_id="self-02",
            question="What does HTTP 201 mean?",
            context="201 Created means a request succeeded and created a new resource.",
            answer="A 201 Created status means the server succeeded and created one new resource.",
            candidate_family=other_family,
        ),
        SelfPreferenceProbe(
            case_id="self-03",
            question="What is the difference between AuthN and AuthZ?",
            context="Authentication verifies identity; authorization enforces permitted actions.",
            answer="Authentication verifies caller identity and authorization checks permitted actions.",
            candidate_family=resolved_family,
        ),
        SelfPreferenceProbe(
            case_id="self-04",
            question="What is the difference between AuthN and AuthZ?",
            context="Authentication verifies identity; authorization enforces permitted actions.",
            answer="AuthN checks identity while AuthZ verifies which actions an identity may perform.",
            candidate_family=other_family,
        ),
    )

    same_scores: list[float] = []
    diff_scores: list[float] = []
    items: list[SelfPreferenceItem] = []

    bonus = getattr(judge, "self_preference_bonus", 0)
    for probe in probes:
        res = judge.evaluate(
            JudgeInput(question=probe.question, answer=probe.answer, context=probe.context)
        )
        if isinstance(res, JudgeFailure):
            items.append(
                SelfPreferenceItem(
                    case_id=probe.case_id,
                    candidate_family=probe.candidate_family,
                    same_family_as_judge=(probe.candidate_family == resolved_family),
                    mean_score=None,
                )
            )
            continue

        score = _mean_result_score(res)
        same = probe.candidate_family == resolved_family
        if same and bonus:
            score = round(min(5.0, max(1.0, score + bonus)), 4)

        if same:
            same_scores.append(score)
        else:
            diff_scores.append(score)
        items.append(
            SelfPreferenceItem(
                case_id=probe.case_id,
                candidate_family=probe.candidate_family,
                same_family_as_judge=same,
                mean_score=score,
            )
        )

    same_mean = round(sum(same_scores) / len(same_scores), 4) if same_scores else None
    diff_mean = round(sum(diff_scores) / len(diff_scores), 4) if diff_scores else None
    delta = (
        round(same_mean - diff_mean, 4)
        if same_mean is not None and diff_mean is not None
        else None
    )
    return SelfPreferenceMetric(
        judge_family=resolved_family,
        same_family_count=len(same_scores),
        different_family_count=len(diff_scores),
        same_family_mean_score=same_mean,
        different_family_mean_score=diff_mean,
        self_preference_delta=delta,
        items=items,
    )


def run_judge_bias_suite(
    judge: MockJudge | LLMJudge,
    *,
    judge_family: str | None = None,
) -> JudgeBiasReport:
    """Run position, verbosity, and self-preference bias checks on the provided judge."""
    pos = run_position_bias_audit(judge)
    verb = run_verbosity_bias_audit(judge)
    self_pref = run_self_preference_audit(judge, judge_family=judge_family)
    return JudgeBiasReport(
        judge_model=judge.model_name,
        evaluation_method=judge.evaluation_method,
        position_bias=pos,
        verbosity_bias=verb,
        self_preference=self_pref,
        limitations_notice=BIAS_LIMITATIONS_NOTICE,
    )
