"""Unit tests for LLM-as-a-Judge, MockJudge, validation, calibration, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from eval_platform.config import Settings
from eval_platform.judge import (
    CalibrationExample,
    DimensionExplanations,
    EnsembleJudge,
    GroundednessStatus,
    JudgeEvaluationMethod,
    JudgeFailure,
    JudgeFlags,
    JudgeInput,
    JudgeOutputValidationError,
    JudgeResult,
    LLMJudge,
    MockJudge,
    PairwiseJudgeInput,
    PairwiseJudgeResult,
    cohens_kappa,
    create_judge,
    load_calibration_dataset,
    parse_judge_output,
    run_calibration,
    run_judge_bias_suite,
    spearman_correlation,
)
from eval_platform.judge.__main__ import main as judge_cli_main
from eval_platform.providers import OpenAICompatibleProvider, ProviderTimeoutError

REPO_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_PATH = REPO_ROOT / "data" / "datasets" / "judge_calibration.jsonl"


def _valid_judge_json(*, with_context: bool = True) -> str:
    return json.dumps(
        {
            "relevance_score": 5,
            "groundedness_status": "applicable" if with_context else "not_applicable",
            "groundedness_score": 4 if with_context else None,
            "completeness_score": 5,
            "explanations": {
                "relevance": "Directly answers the question.",
                "groundedness": "Supported by context." if with_context else "No context supplied.",
                "completeness": "Covers all requested points.",
            },
            "overall_summary": "Strong answer meeting rubric criteria.",
            "flags": {
                "has_unsupported_claims": False,
                "has_missing_information": False,
            },
        }
    )


def test_judge_input_and_output_schema_validation() -> None:
    inp = JudgeInput(question="What is HTTP 201?", answer="201 Created.", context=["doc1", "  "])
    assert inp.has_context() is True
    assert inp.normalized_context() == "doc1"

    no_ctx = JudgeInput(question="What is HTTP 201?", answer="201 Created.", context="   ")
    assert no_ctx.has_context() is False
    assert no_ctx.normalized_context() is None

    with pytest.raises(ValidationError):
        JudgeInput(question="  ", answer="ok")

    valid_res = JudgeResult(
        relevance_score=5,
        groundedness_score=4,
        groundedness_status=GroundednessStatus.APPLICABLE,
        completeness_score=5,
        explanations=DimensionExplanations(
            relevance="On topic",
            groundedness="Grounded",
            completeness="Complete",
        ),
        overall_summary="Good answer.",
        flags=JudgeFlags(),
        judge_model="gpt-4o-mini",
        evaluation_method=JudgeEvaluationMethod.LLM_PROVIDER,
        latency_ms=10.5,
    )
    assert valid_res.relevance_score == 5

    # Reject non-integer / out-of-range / inconsistent groundedness scores.
    with pytest.raises(ValidationError):
        JudgeResult(
            relevance_score=6,
            groundedness_score=None,
            groundedness_status=GroundednessStatus.NOT_APPLICABLE,
            completeness_score=4,
            explanations=DimensionExplanations(
                relevance="a", groundedness="b", completeness="c"
            ),
            overall_summary="Bad score",
            flags=JudgeFlags(),
            judge_model="m",
            evaluation_method=JudgeEvaluationMethod.MOCK_JUDGE,
            latency_ms=1.0,
        )

    with pytest.raises(ValidationError):
        JudgeResult(
            relevance_score=4.5,  # type: ignore[arg-type]
            groundedness_score=None,
            groundedness_status=GroundednessStatus.NOT_APPLICABLE,
            completeness_score=4,
            explanations=DimensionExplanations(
                relevance="a", groundedness="b", completeness="c"
            ),
            overall_summary="Float score rejected",
            flags=JudgeFlags(),
            judge_model="m",
            evaluation_method=JudgeEvaluationMethod.MOCK_JUDGE,
            latency_ms=1.0,
        )

    with pytest.raises(ValidationError):
        JudgeResult(
            relevance_score=4,
            groundedness_score=5,
            groundedness_status=GroundednessStatus.NOT_APPLICABLE,
            completeness_score=4,
            explanations=DimensionExplanations(
                relevance="a", groundedness="b", completeness="c"
            ),
            overall_summary="Inconsistent N/A",
            flags=JudgeFlags(),
            judge_model="m",
            evaluation_method=JudgeEvaluationMethod.MOCK_JUDGE,
            latency_ms=1.0,
        )


def test_parse_judge_output_rejects_malformed_json_and_invalid_scores() -> None:
    parsed = parse_judge_output(
        f"```json\n{_valid_judge_json(with_context=False)}\n```",
        has_context=False,
        judge_model="test-model",
        latency_ms=5.0,
    )
    assert parsed.groundedness_status == GroundednessStatus.NOT_APPLICABLE
    assert parsed.groundedness_score is None
    assert parsed.flags.is_mock is False

    with pytest.raises(JudgeOutputValidationError, match="Malformed JSON"):
        parse_judge_output("{not valid json", has_context=True, judge_model="m", latency_ms=1.0)

    # Reject hallucinated groundedness score when no context was supplied.
    with pytest.raises(JudgeOutputValidationError, match="No retrieved context"):
        parse_judge_output(
            _valid_judge_json(with_context=True),
            has_context=False,
            judge_model="m",
            latency_ms=1.0,
        )

    # Reject boolean / float / out-of-range scores without silent coercion.
    bad_score_payload = json.loads(_valid_judge_json(with_context=True))
    bad_score_payload["relevance_score"] = True
    with pytest.raises(JudgeOutputValidationError, match="schema validation"):
        parse_judge_output(
            json.dumps(bad_score_payload),
            has_context=True,
            judge_model="m",
            latency_ms=1.0,
        )


def test_mock_judge_reproducibility_strong_weak_and_missing_context() -> None:
    judge = MockJudge()

    strong_input = JudgeInput(
        question="What does HTTP 201 mean?",
        context="A 201 Created status means the server fulfilled a request and created a new resource.",
        answer="HTTP 201 Created means the server fulfilled the request and created a new resource.",
    )
    res_1 = judge.evaluate(strong_input)
    res_2 = judge.evaluate(strong_input)

    assert res_1.relevance_score == res_2.relevance_score >= 4
    assert res_1.groundedness_score == res_2.groundedness_score >= 4
    assert res_1.completeness_score == res_2.completeness_score >= 3
    assert res_1.evaluation_method == JudgeEvaluationMethod.MOCK_JUDGE
    assert res_1.flags.is_mock is True
    assert "mock" in res_1.overall_summary.lower()

    weak_irrelevant = judge.evaluate(
        JudgeInput(
            question="What does HTTP 401 Unauthorized mean?",
            context="401 Unauthorized indicates missing or invalid authentication credentials.",
            answer="B-tree database indexes speed up SQL table joins.",
        )
    )
    assert weak_irrelevant.relevance_score == 1
    assert weak_irrelevant.groundedness_score <= 2
    assert weak_irrelevant.completeness_score == 1
    assert weak_irrelevant.flags.has_unsupported_claims is True

    unsupported_claims = judge.evaluate(
        JudgeInput(
            question="How long are audit logs stored?",
            context="Audit logs are retained for 90 days.",
            answer="Audit logs are stored for 365 days across 12 continents.",
        )
    )
    assert unsupported_claims.groundedness_score <= 2
    assert unsupported_claims.flags.has_unsupported_claims is True

    no_context = judge.evaluate(
        JudgeInput(
            question="Why should API keys not be hardcoded?",
            answer="Hardcoding API keys exposes credentials in source control; store them in environment variables.",
            context=None,
        )
    )
    assert no_context.groundedness_status == GroundednessStatus.NOT_APPLICABLE
    assert no_context.groundedness_score is None
    assert "not applicable" in no_context.explanations.groundedness.lower()


def test_llm_judge_uses_mocked_http_provider_without_real_network_and_handles_errors() -> None:
    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": _valid_judge_json(with_context=True)}}
                ],
            },
        )

    ok_client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    provider = OpenAICompatibleProvider(api_key="sk-test-key", client=ok_client)
    judge = create_judge(provider=provider)
    assert isinstance(judge, LLMJudge)

    result = judge.evaluate(
        JudgeInput(
            question="What is HTTP 201?",
            context="201 Created means a resource was created.",
            answer="HTTP 201 indicates a resource was created.",
        )
    )
    assert isinstance(result, JudgeResult)
    assert result.evaluation_method == JudgeEvaluationMethod.LLM_PROVIDER
    assert result.flags.is_mock is False
    assert result.judge_model == "gpt-4o-mini"

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"finish_reason": "stop", "message": {"content": "Not JSON at all"}}],
            },
        )

    bad_provider = OpenAICompatibleProvider(
        api_key="sk-never-expose-secret",
        client=httpx.Client(transport=httpx.MockTransport(bad_json_handler)),
    )
    bad_outcome = LLMJudge(bad_provider).evaluate(
        JudgeInput(question="Q", answer="A", context="C")
    )
    assert isinstance(bad_outcome, JudgeFailure)
    assert bad_outcome.error_category == "invalid_judge_output"
    assert "sk-never-expose-secret" not in str(bad_outcome)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_provider = OpenAICompatibleProvider(
        api_key="sk-timeout-secret",
        client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    timeout_outcome = LLMJudge(timeout_provider).evaluate(
        JudgeInput(question="Q", answer="A")
    )
    assert isinstance(timeout_outcome, JudgeFailure)
    assert timeout_outcome.error_category == "provider_error"
    assert "sk-timeout-secret" not in str(timeout_outcome)


def test_calibration_dataset_mae_agreement_na_handling_and_disagreements() -> None:
    examples = load_calibration_dataset(CALIBRATION_PATH)
    assert len(examples) == 110
    na_examples = [
        ex for ex in examples if ex.groundedness_status == GroundednessStatus.NOT_APPLICABLE
    ]
    assert len(na_examples) == 23

    mock_judge = create_judge(Settings(_env_file=None, provider_mode="mock"))
    assert isinstance(mock_judge, MockJudge)

    report = run_calibration(CALIBRATION_PATH, mock_judge, disagreement_threshold=2)
    assert report.total_examples == 110
    assert report.evaluated_examples == 110
    assert report.failed_examples == 0
    assert report.groundedness_comparable_count == 87  # Excludes the 23 not_applicable items
    assert report.relevance_mae is not None
    assert report.groundedness_mae is not None
    assert report.completeness_mae is not None
    assert report.relevance_cohens_kappa is not None
    assert report.groundedness_cohens_kappa is not None
    assert report.completeness_cohens_kappa is not None
    assert report.relevance_spearman is not None and report.relevance_spearman > 0.5
    assert report.groundedness_spearman is not None and report.groundedness_spearman > 0.5
    assert report.completeness_spearman is not None and report.completeness_spearman > 0.5
    assert "illustrative" in report.limitations_notice.lower()

    na_items = [item for item in report.items if item.id in {"cal-008", "cal-009"}]
    assert all(item.groundedness_comparable is False for item in na_items)
    assert all(item.groundedness_abs_error is None for item in na_items)

    # Synthetic calibration test verifying exact MAE, exact agreements, and disagreement detection.
    synthetic_examples = [
        CalibrationExample(
            id="s-1",
            question="What is HTTP 201?",
            context="HTTP 201 Created means a new resource was created.",
            answer="HTTP 201 Created means a new resource was created.",
            human_relevance_score=5,
            groundedness_status=GroundednessStatus.APPLICABLE,
            human_groundedness_score=5,
            human_completeness_score=5,
            human_rationale="Strong exact match.",
        ),
        CalibrationExample(
            id="s-2",
            question="Why should API keys stay secret?",
            context=None,
            answer="API keys grant access so exposing them allows unauthorized usage.",
            human_relevance_score=1,  # Deliberate disagreement with MockJudge (which scores high relevance)
            groundedness_status=GroundednessStatus.NOT_APPLICABLE,
            human_groundedness_score=None,
            human_completeness_score=4,
            human_rationale="Synthetic disagreement check.",
        ),
    ]

    class FixedJudge(MockJudge):
        def evaluate(self, judge_input: JudgeInput) -> JudgeResult:
            has_ctx = judge_input.has_context()
            return JudgeResult(
                relevance_score=5,
                groundedness_score=4 if has_ctx else None,
                groundedness_status=(
                    GroundednessStatus.APPLICABLE
                    if has_ctx
                    else GroundednessStatus.NOT_APPLICABLE
                ),
                completeness_score=4,
                explanations=DimensionExplanations(
                    relevance="r", groundedness="g", completeness="c"
                ),
                overall_summary="Fixed mock evaluation.",
                flags=JudgeFlags(is_mock=True),
                judge_model="fixed-mock",
                evaluation_method=JudgeEvaluationMethod.MOCK_JUDGE,
                latency_ms=1.0,
            )

    syn_report = run_calibration(synthetic_examples, FixedJudge(), disagreement_threshold=2)
    assert syn_report.groundedness_comparable_count == 1
    assert syn_report.groundedness_mae == 1.0  # |4 - 5| / 1
    assert syn_report.relevance_mae == 2.0  # (|5 - 5| + |5 - 1|) / 2
    assert syn_report.completeness_mae == 0.5  # (|4 - 5| + |4 - 4|) / 2
    assert syn_report.relevance_exact_agreements == 1
    assert syn_report.groundedness_exact_agreements == 0
    assert syn_report.completeness_exact_agreements == 1
    assert syn_report.significant_disagreement_ids == ["s-2"]


def test_judge_cli_evaluate_and_calibrate_export(tmp_path: Path, capsys) -> None:
    eval_out_file = tmp_path / "single_judge.json"
    exit_eval = judge_cli_main(
        [
            "evaluate",
            "--question",
            "What does HTTP 201 mean?",
            "--context",
            "A 201 Created status means a new resource was created.",
            "--answer",
            "HTTP 201 Created means a new resource was created.",
            "--output",
            str(eval_out_file),
        ]
    )
    assert exit_eval == 0
    eval_payload = json.loads(capsys.readouterr().out)
    assert eval_payload["status"] == "ok"
    assert eval_payload["flags"]["is_mock"] is True
    assert eval_out_file.exists()

    cal_out_file = tmp_path / "calibration_report.json"
    exit_cal = judge_cli_main(
        [
            "calibrate",
            "--dataset",
            str(CALIBRATION_PATH),
            "--output",
            str(cal_out_file),
        ]
    )
    assert exit_cal == 0
    cal_payload = json.loads(capsys.readouterr().out)
    assert cal_payload["total_examples"] == 110
    assert cal_payload["groundedness_comparable_count"] == 87
    assert cal_out_file.exists()
    exported = json.loads(cal_out_file.read_text(encoding="utf-8"))
    assert exported["total_examples"] == 110


def test_agreement_metrics_and_undefined_edge_cases() -> None:
    assert cohens_kappa([5, 4, 3, 2, 1], [5, 4, 3, 2, 1]) == pytest.approx(1.0)
    assert spearman_correlation([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert spearman_correlation([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    # Zero variance / constant inputs return None rather than fabricating 0.0
    assert cohens_kappa([5, 5, 5], [5, 5, 5]) is None
    assert spearman_correlation([5, 5, 5], [1, 2, 3]) is None
    assert spearman_correlation([1], [1]) is None


def test_pairwise_bias_and_ensemble_judge() -> None:
    neutral_judge = MockJudge()
    pw = neutral_judge.evaluate_pairwise(
        PairwiseJudgeInput(
            question="What does HTTP 201 mean?",
            context="201 Created means a new resource was created.",
            answer_a="HTTP 201 Created means a new resource was created.",
            answer_b="PostgreSQL tables store rows.",
        )
    )
    assert isinstance(pw, PairwiseJudgeResult)
    assert pw.winner == "A"
    assert pw.is_mock is True

    # Neutral MockJudge has 0.0 position bias; simulated first-slot biased judge detects position bias
    neutral_bias = run_judge_bias_suite(neutral_judge)
    assert neutral_bias.position_bias.position_bias_rate == pytest.approx(0.0)
    assert neutral_bias.position_bias.position_consistency_rate == pytest.approx(1.0)

    pos_biased = MockJudge(model_name="openai/mock-biased", position_bias_preference="first")
    pos_rep = run_judge_bias_suite(pos_biased)
    assert pos_rep.position_bias.position_bias_rate == pytest.approx(1.0)
    assert pos_rep.position_bias.first_slot_bias_count == 4

    verb_biased = MockJudge(model_name="anthropic/mock-verbose", verbosity_bias_bonus=2, self_preference_bonus=1)
    verb_rep = run_judge_bias_suite(verb_biased)
    assert verb_rep.verbosity_bias.mean_score_inflation is not None
    assert verb_rep.verbosity_bias.mean_score_inflation >= 0.0
    assert verb_rep.self_preference.judge_family == "anthropic"
    assert verb_rep.self_preference.self_preference_delta is not None and verb_rep.self_preference.self_preference_delta > 0.0

    # Ensemble judge flags disagreement when spread >= threshold
    ens = EnsembleJudge(
        [
            MockJudge(model_name="m-standard", strictness_offset=0),
            MockJudge(model_name="m-strict", strictness_offset=-2),
        ],
        disagreement_threshold=2,
    )
    ens_res = ens.evaluate(
        JudgeInput(
            question="What does HTTP 201 mean?",
            context="201 Created means a new resource was created.",
            answer="HTTP 201 Created means a new resource was created.",
        )
    )
    assert ens_res.judges_count == 2
    assert ens_res.successful_judges == 2
    assert ens_res.has_disagreement is True
    assert ens_res.relevance_spread is not None and ens_res.relevance_spread >= 2

    # Mocked HTTP pairwise LLMJudge + bad JSON rejection
    def ok_pw_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "winner": "B",
                                    "rationale": "Candidate B covers more detail.",
                                    "score_a": 3.5,
                                    "score_b": 4.8,
                                    "confidence": 0.9,
                                }
                            )
                        },
                    }
                ],
            },
        )

    pw_llm = LLMJudge(
        OpenAICompatibleProvider(
            api_key="sk-test-key",
            client=httpx.Client(transport=httpx.MockTransport(ok_pw_handler)),
        )
    )
    pw_res = pw_llm.evaluate_pairwise(
        PairwiseJudgeInput(question="Q", answer_a="A", answer_b="B")
    )
    assert isinstance(pw_res, PairwiseJudgeResult)
    assert pw_res.winner == "B"
    assert pw_res.is_mock is False

    assert judge_cli_main(["bias"]) == 0
    assert (
        judge_cli_main(
            [
                "pairwise",
                "--question",
                "What does HTTP 201 mean?",
                "--answer-a",
                "HTTP 201 Created creates a resource.",
                "--answer-b",
                "Unknown.",
            ]
        )
        == 0
    )
    assert (
        judge_cli_main(
            [
                "ensemble",
                "--question",
                "What does HTTP 201 mean?",
                "--answer",
                "HTTP 201 Created creates a resource.",
            ]
        )
        == 0
    )
