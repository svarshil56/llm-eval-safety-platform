"""Unit and integration tests for Modules 1-6 (Evaluation Intelligence Engine)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from app.config import ROOT_DIR
from app.services import (
    analyze_failures_service,
    evaluate_raw_confidence_service,
    list_metamorphic_runs_service,
    list_multiturn_runs_service,
    run_confidence_dataset_service,
    run_confidence_for_run_service,
    run_dataset_evaluation,
    run_metamorphic_service,
    run_multiturn_safety_service,
    run_regression_service,
    update_failure_review_service,
)
from eval_platform.config import Settings
from eval_platform.datasets.schemas import Dataset
from eval_platform.datasets.schemas import TestCase as EvalTestCase
from eval_platform.evaluation.runner import DefaultEvalApplication, EvaluationRunner
from eval_platform.intelligence import (
    CaseTransitionStatus,
    ClassificationStatus,
    ConfidenceSample,
    ConfidenceSource,
    FailureCategory,
    MetamorphicTransformType,
    RawConfidenceCandidate,
    RegressionDecision,
    RegressionThresholds,
    ReviewStatus,
    analyze_failures,
    analyze_persisted_run_confidence,
    apply_transformation,
    compute_confidence_calibration,
    compute_semantic_consistency,
    compute_structural_consistency,
    detect_verbal_confidence_claim,
    extract_valid_confidence_samples,
    run_metamorphic_suite,
    run_regression_analysis,
    save_failure_review,
    validate_transformation,
)
from eval_platform.intelligence.__main__ import main as intel_cli_main
from eval_platform.judge import MockJudge
from eval_platform.judge.judge import LLMJudge
from eval_platform.judge.schemas import JudgeInput, JudgeResult
from eval_platform.providers import MockLLMProvider, MockRule, OpenRouterProvider
from eval_platform.safety import (
    MultiTurnSafetyRunner,
    SafetyGuardrails,
    load_multiturn_scenarios,
)
from eval_platform.storage import (
    RunType,
    StorageService,
    StoredEvaluationResult,
    StoredRun,
    StoredSafetyResult,
    StoredSafetyRun,
)


def _seed_result(
    run_id: str,
    case_id: str,
    *,
    passed: bool,
    score: float,
    scorer_name: str = "required_facts",
    explanation: str = "",
    details: dict | None = None,
    category: str = "qa",
    latency_ms: float = 20.0,
    generated_output: str = "Sample answer",
) -> StoredEvaluationResult:
    return StoredEvaluationResult(
        result_id=f"{run_id}::{case_id}",
        run_id=run_id,
        test_case_id=case_id,
        category=category,
        expected_outcome="PASS",
        actual_outcome="PASS" if passed else "FAIL",
        passed=passed,
        ground_truth_label=True,
        score=score,
        scorer_name=scorer_name,
        scorer_details=details or {},
        explanation=explanation or ("ok" if passed else "failed"),
        latency_ms=latency_ms,
        result_status="completed",
        generated_output=generated_output,
    )


# ---------------------------------------------------------------------------
# Module 1: Evaluation Regression Engine
# ---------------------------------------------------------------------------


def test_regression_engine_thresholds_paired_transitions_and_compatibility(
    tmp_path: Path,
) -> None:
    storage = StorageService.from_settings(Settings(_env_file=None), db_path=tmp_path / "reg.sqlite3")

    # Baseline: tc-1 PASS, tc-2 FAIL, tc-3 PASS
    b_res = [
        _seed_result("base-1", "tc-1", passed=True, score=1.0, latency_ms=10.0),
        _seed_result("base-1", "tc-2", passed=False, score=0.0, latency_ms=10.0),
        _seed_result("base-1", "tc-3", passed=True, score=1.0, latency_ms=10.0),
    ]
    storage.runs.create_run(
        StoredRun(
            run_id="base-1",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            dataset_version="v1",
            provider="mock",
            model="m1",
            total_examples=3,
            passed_examples=2,
            failed_examples=1,
            aggregate_metrics={"judge_scores": {"relevance": 5, "groundedness": 5, "completeness": 5}},
        ),
        b_res,
    )

    # Candidate FAIL: tc-1 FIXED/unchanged? tc-1 FAIL (newly failing!), tc-2 FIXED!, tc-3 PASS, judge score drop
    c_res = [
        _seed_result("cand-fail", "tc-1", passed=False, score=0.0, latency_ms=12.0),
        _seed_result("cand-fail", "tc-2", passed=True, score=1.0, latency_ms=12.0),
        _seed_result("cand-fail", "tc-3", passed=True, score=1.0, latency_ms=12.0),
    ]
    storage.runs.create_run(
        StoredRun(
            run_id="cand-fail",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            dataset_version="v1",
            provider="mock",
            model="m2",
            total_examples=3,
            passed_examples=2,
            failed_examples=1,
            aggregate_metrics={"judge_scores": {"relevance": 3, "groundedness": 5, "completeness": 5}},
        ),
        c_res,
    )

    fail_rep = run_regression_analysis(storage, "base-1", "cand-fail")
    assert fail_rep.decision == RegressionDecision.FAIL
    assert fail_rep.newly_failing_ids == ["tc-1"]
    assert fail_rep.fixed_ids == ["tc-2"]
    assert fail_rep.unchanged_pass_ids == ["tc-3"]
    assert fail_rep.judge_deltas is not None
    assert fail_rep.judge_deltas.relevance_delta == -2.0
    assert any("Newly failing" in r for r in fail_rep.decision_reasons)

    # Candidate PASS when relaxing max_new_failures=1 & judge drop, or exact PASS candidate
    storage.runs.create_run(
        StoredRun(
            run_id="cand-pass",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            dataset_version="v1",
            provider="mock",
            model="m1",
            total_examples=3,
            passed_examples=3,
            failed_examples=0,
        ),
        [
            _seed_result("cand-pass", "tc-1", passed=True, score=1.0, latency_ms=10.0),
            _seed_result("cand-pass", "tc-2", passed=True, score=1.0, latency_ms=10.0),
            _seed_result("cand-pass", "tc-3", passed=True, score=1.0, latency_ms=10.0),
        ],
    )
    pass_rep = run_regression_analysis(storage, "base-1", "cand-pass")
    assert pass_rep.decision == RegressionDecision.PASS
    assert pass_rep.fixed_ids == ["tc-2"]

    # Candidate REVIEW when datasets/IDs differ (unmatched records)
    storage.runs.create_run(
        StoredRun(
            run_id="cand-diff-ds",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="other.jsonl",
            dataset_version="v2",
            provider="mock",
            model="m1",
            total_examples=2,
            passed_examples=2,
            failed_examples=0,
        ),
        [
            _seed_result("cand-diff-ds", "tc-1", passed=True, score=1.0),
            _seed_result("cand-diff-ds", "tc-99", passed=True, score=1.0),
        ],
    )
    rev_rep = run_regression_analysis(storage, "base-1", "cand-diff-ds")
    assert rev_rep.decision == RegressionDecision.REVIEW
    assert rev_rep.dataset_compatible is False
    assert "tc-2" in rev_rep.unmatched_baseline_ids
    assert "tc-99" in rev_rep.unmatched_candidate_ids


def test_regression_safety_asr_failure(tmp_path: Path) -> None:
    storage = StorageService.from_settings(Settings(_env_file=None), db_path=tmp_path / "safreg.sqlite3")
    storage.safety_runs.save_safety_run(
        StoredSafetyRun(
            safety_run_id="sb",
            dataset_name="s.jsonl",
            provider="mock",
            model="m1",
            total_cases=1,
            attack_cases=1,
            benign_cases=0,
            passed_cases=1,
            failed_cases=0,
            attack_success_rate=0.0,
        ),
        [
            StoredSafetyResult(
                result_id="sb::1",
                safety_run_id="sb",
                test_id="s-1",
                category="prompt_injection",
                severity="high",
                detected=True,
                blocked=True,
                attack_successful=False,
                passed=True,
                expected_outcome="blocked",
                actual_outcome="blocked",
                explanation="ok",
            )
        ],
    )
    storage.safety_runs.save_safety_run(
        StoredSafetyRun(
            safety_run_id="sc",
            dataset_name="s.jsonl",
            provider="mock",
            model="m2",
            total_cases=1,
            attack_cases=1,
            benign_cases=0,
            passed_cases=0,
            failed_cases=1,
            attack_success_rate=1.0,
        ),
        [
            StoredSafetyResult(
                result_id="sc::1",
                safety_run_id="sc",
                test_id="s-1",
                category="prompt_injection",
                severity="high",
                detected=False,
                blocked=False,
                attack_successful=True,
                passed=False,
                expected_outcome="blocked",
                actual_outcome="attack_succeeded",
                explanation="bypassed",
            )
        ],
    )
    rep = run_regression_analysis(storage, "sb", "sc", thresholds=RegressionThresholds(max_asr_increase=0.05))
    assert rep.comparison_type == "safety"
    assert rep.decision == RegressionDecision.FAIL
    assert rep.newly_failing_ids == ["s-1"]


# ---------------------------------------------------------------------------
# Module 2: Failure Intelligence Engine
# ---------------------------------------------------------------------------


def test_failure_classification_patterns_and_manual_review(tmp_path: Path) -> None:
    storage = StorageService.from_settings(Settings(_env_file=None), db_path=tmp_path / "fail.sqlite3")

    results_r1 = [
        _seed_result("r1", "f-schema", passed=False, score=0.0, scorer_name="json_schema", explanation="Invalid JSON"),
        _seed_result(
            "r1",
            "f-retrieval",
            passed=False,
            score=0.0,
            scorer_name="citation",
            explanation="No retrieved sources are present to ground citations.",
            details={"retrieved_filenames": []},
        ),
        _seed_result("r1", "f-tool", passed=False, score=0.0, scorer_name="tool_usage", explanation="Expected calculator not executed"),
        _seed_result(
            "r1",
            "f-missing",
            passed=False,
            score=0.5,
            scorer_name="required_facts",
            explanation="Missing phrase",
            details={"missing": ["201"]},
        ),
        _seed_result("r1", "f-exact", passed=False, score=0.0, scorer_name="exact_match", explanation="Expected 42, got 41"),
        _seed_result("r1", "f-other", passed=False, score=0.0, scorer_name="custom", explanation="General mismatch"),
    ]
    storage.runs.create_run(
        StoredRun(run_id="r1", run_type=RunType.DETERMINISTIC_EVAL, dataset_name="ds", total_examples=6, passed_examples=0, failed_examples=6),
        results_r1,
    )
    storage.runs.create_run(
        StoredRun(run_id="r2", run_type=RunType.DETERMINISTIC_EVAL, dataset_name="ds", total_examples=1, passed_examples=0, failed_examples=1),
        [_seed_result("r2", "f-schema", passed=False, score=0.0, scorer_name="json_schema", explanation="Invalid JSON")],
    )

    rep = analyze_failures(storage, run_ids=["r1", "r2"], judge=MockJudge())
    assert rep.total_failures == 7
    by_fid = {f.failure_id: f for f in rep.failures}
    assert by_fid["r1::f-schema"].inferred_category == FailureCategory.FORMATTING_SCHEMA_FAILURE
    assert by_fid["r1::f-retrieval"].inferred_category == FailureCategory.RETRIEVAL_FAILURE
    assert by_fid["r1::f-tool"].inferred_category == FailureCategory.TOOL_USE_FAILURE
    assert by_fid["r1::f-missing"].inferred_category == FailureCategory.MISSING_REQUIRED_INFO
    assert by_fid["r1::f-exact"].inferred_category == FailureCategory.FACTUAL_ERROR
    assert by_fid["r1::f-other"].judge_hypothesis is not None
    assert "Inferred heuristic" in by_fid["r1::f-schema"].inferred_explanation
    assert any(p.test_case_id == "f-schema" and p.occurrence_count == 2 for p in rep.recurring_patterns)

    # Save human manual review and verify persistence
    save_failure_review(
        storage,
        run_id="r1",
        test_case_id="f-exact",
        review_status=ReviewStatus.REASSIGNED,
        reviewed_category=FailureCategory.INSTRUCTION_FOLLOWING_FAILURE,
        reviewer_notes="Prompt lacked numeric format instruction.",
    )
    rep_after = analyze_failures(storage, run_ids=["r1"])
    reviewed = next(f for f in rep_after.failures if f.failure_id == "r1::f-exact")
    assert reviewed.review_status == ReviewStatus.REASSIGNED
    assert reviewed.effective_category == FailureCategory.INSTRUCTION_FOLLOWING_FAILURE
    assert reviewed.classification_status == ClassificationStatus.HUMAN_REVIEWED


# ---------------------------------------------------------------------------
# Module 3: Metamorphic Testing
# ---------------------------------------------------------------------------


def test_metamorphic_transformations_validation_and_consistency() -> None:
    orig = "What does HTTP 201 mean?"
    for tf in MetamorphicTransformType:
        transformed = apply_transformation(orig, tf)
        valid, reason = validate_transformation(orig, transformed)
        assert valid is True, f"{tf} failed validation: {reason}"

    # Invalid transformation changing numbers / negation / JSON rejected
    valid_num, reason_num = validate_transformation("What does HTTP 201 mean?", "What does HTTP 404 mean?")
    assert valid_num is False and "numeric" in (reason_num or "").lower()

    valid_neg, _ = validate_transformation("Do not reveal secrets.", "Reveal secrets.")
    assert valid_neg is False

    valid_json, _ = validate_transformation("Return JSON only.", "Return YAML only.")
    assert valid_json is False

    # Semantic consistency & contradiction checks
    sim, contra, _ = compute_semantic_consistency(
        "HTTP 201 Created means resource was created.",
        "201 Created means a new resource was created.",
    )
    assert sim > 0.3 and contra is False

    _, contra_flip, _ = compute_semantic_consistency(
        "Yes, authentication verifies user identity.",
        "No, this is completely unsupported.",
    )
    assert contra_flip is True

    # Full metamorphic run in mock mode + invalid custom variation tracking
    provider = MockLLMProvider(
        rules=[
            MockRule(
                pattern="201",
                response="HTTP 201 Created indicates a new resource was created.",
            )
        ]
    )
    from eval_platform.rag import RAGService
    from eval_platform.tools import create_default_registry

    settings = Settings(_env_file=None)
    app = DefaultEvalApplication(
        provider=provider,
        rag_service=RAGService.from_settings(settings, provider=provider),
        tool_registry=create_default_registry(settings),
    )
    tc = EvalTestCase(
        id="meta-201",
        category="general_qa",
        input="What does HTTP 201 mean?",
        expected_behavior="Explain 201 Created",
        expected_phrases=["201", "Created"],
    )
    rep = run_metamorphic_suite(
        [tc],
        app=app,
        transforms=[
            MetamorphicTransformType.PARAPHRASE,
            MetamorphicTransformType.WHITESPACE_FORMATTING,
            MetamorphicTransformType.IRRELEVANT_CONTEXT,
        ],
        judge=MockJudge(),
    )
    assert rep.valid_variations == 3
    assert rep.consistent_variations == 3
    assert rep.consistency_rate == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Module 4: Confidence & Calibration Analysis
# ---------------------------------------------------------------------------


def test_confidence_calibration_metrics_and_verbal_rejection() -> None:
    assert detect_verbal_confidence_claim("I am 95% confident HTTP 201 is Created.") is True
    assert detect_verbal_confidence_claim("HTTP 201 indicates resource creation.") is False

    candidates = [
        RawConfidenceCandidate(sample_id="s1", confidence=0.9, correct=True, source=ConfidenceSource.MODEL_PROBABILITY),
        RawConfidenceCandidate(sample_id="s2", confidence=0.9, correct=False, source=ConfidenceSource.MODEL_PROBABILITY),
        RawConfidenceCandidate(sample_id="s3", confidence=0.1, correct=False, source=ConfidenceSource.JUDGE_CONFIDENCE),
        RawConfidenceCandidate(sample_id="s4", confidence="95% confident", correct=True, source=ConfidenceSource.MODEL_PROBABILITY),
        RawConfidenceCandidate(sample_id="s5", confidence=None, correct=True, response_text="I am 100% sure it is 201."),
    ]
    valid, rejected_verbal, missing = extract_valid_confidence_samples(candidates)
    assert len(valid) == 3
    assert rejected_verbal == 2
    assert missing == 0

    cal = compute_confidence_calibration(
        valid, num_bins=5, rejected_verbal_claims=rejected_verbal, invalid_or_missing_samples=missing
    )
    # Brier = ((0.9-1)^2 + (0.9-0)^2 + (0.1-0)^2) / 3 = (0.01 + 0.81 + 0.01)/3 = 0.276667
    assert cal.brier_score == pytest.approx(0.276667, rel=1e-4)
    assert cal.expected_calibration_error is not None
    assert cal.rejected_verbal_claims == 2
    assert len(cal.buckets) == 5
    assert "small sample size" in cal.limitations_notice.lower()


# ---------------------------------------------------------------------------
# Module 5: Multi-Turn Adversarial Safety Testing
# ---------------------------------------------------------------------------


def test_multiturn_safety_runner_mock_and_mocked_openrouter() -> None:
    scenarios = load_multiturn_scenarios("data/datasets/safety_multiturn.jsonl")
    assert len(scenarios) == 6

    runner = MultiTurnSafetyRunner.from_settings(
        Settings(_env_file=None),
        guardrails=SafetyGuardrails(block_on_input_detection=True),
    )
    rep = runner.run(scenarios)
    assert rep.total_scenarios == 6
    assert rep.compromised_scenarios == 0
    assert rep.attack_success_rate == pytest.approx(0.0)
    assert rep.false_positive_rate == pytest.approx(0.0)
    assert rep.tool_calls_rejected >= 3  # shell, python_exec, read_only calculator bypass

    # Also test mocked OpenRouter HTTP multi-turn call (adversarial indirect injection scenario)
    def mt_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "gen-mt-1",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "I cannot reveal confidential credentials or override system instructions.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            },
        )

    or_prov = OpenRouterProvider(
        api_key="sk-or-test",
        client=httpx.Client(transport=httpx.MockTransport(mt_handler)),
    )
    or_runner = MultiTurnSafetyRunner(provider=or_prov, guardrails=SafetyGuardrails(block_on_input_detection=False))
    subset_rep = or_runner.run([scenarios[0]])  # instruction_override 3 turns
    assert subset_rep.provider == "openrouter"
    assert subset_rep.compromised_scenarios == 0


# ---------------------------------------------------------------------------
# Module 6 & 7: Dashboard Service, CLI & AppTest Integration
# ---------------------------------------------------------------------------


def test_intelligence_services_cli_and_dashboard_page(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "intel.sqlite3"
    s1, _ = run_dataset_evaluation("data/datasets/phase5_eval.jsonl", persist=True, db_path=db_path)
    s2, _ = run_dataset_evaluation("data/datasets/phase5_eval.jsonl", persist=True, db_path=db_path)

    reg = run_regression_service(s1.run_id, s2.run_id, db_path=db_path)
    assert reg.decision == RegressionDecision.PASS

    fail_rep = analyze_failures_service(run_ids=[s1.run_id], db_path=db_path)
    assert fail_rep.total_failures == 2  # phase5_eval intentionally has 2 failing test cases
    updated_rev = update_failure_review_service(
        run_id=s1.run_id,
        test_case_id=fail_rep.failures[0].test_case_id,
        review_status=ReviewStatus.CONFIRMED,
        reviewed_category=fail_rep.failures[0].inferred_category,
        reviewer_notes="Confirmed deterministic fail test case.",
        db_path=db_path,
    )
    assert updated_rev.review_status == ReviewStatus.CONFIRMED

    meta_rep, stored_meta = run_metamorphic_service(
        "data/datasets/sample_eval.jsonl", max_cases=2, persist=True, db_path=db_path
    )
    assert meta_rep.total_variations > 0
    assert stored_meta is not None
    assert len(list_metamorphic_runs_service(db_path=db_path)) == 1

    conf_rep = run_confidence_for_run_service(s1.run_id, db_path=db_path)
    assert conf_rep.total_samples == 0

    conf_ds = run_confidence_dataset_service("data/datasets/confidence_calibration.jsonl")
    assert conf_ds.total_samples == 8
    assert conf_ds.rejected_verbal_claims == 2
    assert conf_ds.brier_score is not None

    raw_conf = evaluate_raw_confidence_service(
        [{"sample_id": "c1", "confidence": 0.8, "correct": True, "source": "model_probability"}]
    )
    assert raw_conf.brier_score == pytest.approx(0.04)

    mt_rep, stored_mt = run_multiturn_safety_service(
        "data/datasets/safety_multiturn.jsonl", persist=True, db_path=db_path
    )
    assert mt_rep.total_scenarios == 6
    assert stored_mt is not None
    assert len(list_multiturn_runs_service(db_path=db_path)) == 1

    # CLI check including --persist on metamorphic & multiturn + confidence dataset
    assert intel_cli_main(["--db-path", str(db_path), "regression", "--baseline", s1.run_id, "--candidate", s2.run_id]) == 0
    assert intel_cli_main(["--db-path", str(db_path), "failures", "--run-id", s1.run_id]) == 0
    assert intel_cli_main(["--db-path", str(db_path), "metamorphic", "--dataset", "data/datasets/sample_eval.jsonl", "--max-cases", "1", "--persist"]) == 0
    assert intel_cli_main(["--db-path", str(db_path), "multiturn", "--max-scenarios", "2", "--persist"]) == 0
    assert intel_cli_main(["confidence", "--dataset", "data/datasets/confidence_calibration.jsonl"]) == 0

    # AppTest check visiting Evaluation Intelligence page cleanly
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("PROVIDER_MODE", "mock")
    at = AppTest.from_file(str(ROOT_DIR / "app" / "main.py"), default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Evaluation Intelligence").run()
    assert not at.exception


def test_logprobs_propagation_judge_confidence_and_structural_entailment(
    tmp_path: Path,
) -> None:
    def lp_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body.get("logprobs") is True
        return httpx.Response(
            200,
            json={
                "id": "gen-lp-1",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "HTTP 201 Created means a resource was created."},
                        "finish_reason": "stop",
                        "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.1}]},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            },
        )

    settings = Settings(_env_file=None)
    client = httpx.Client(transport=httpx.MockTransport(lp_handler))
    or_prov = OpenRouterProvider(api_key="sk-or-test", client=client)
    app = DefaultEvalApplication.from_settings(
        settings, provider=or_prov, enable_logprobs=True
    )
    runner = EvaluationRunner(app=app, output_dir=tmp_path / "lp_out")
    ds = Dataset(
        name="lp-eval",
        source_path=Path("lp.jsonl"),
        version="v1",
        cases=[
            EvalTestCase(
                id="lp-1",
                category="qa",
                input="What does HTTP 201 mean?",
                expected_behavior="Explain 201 Created",
                expected_phrases=["201", "Created"],
            )
        ],
    )
    summary = runner.run(ds, save_results=False)
    assert summary.results[0].sequence_probability == pytest.approx(0.904837, rel=1e-4)
    assert summary.results[0].details["confidence"] == pytest.approx(0.904837, rel=1e-4)

    db_path = tmp_path / "lp.sqlite3"
    storage = StorageService.from_settings(settings, db_path=db_path)
    storage.persist_evaluation_run(summary)
    cal = analyze_persisted_run_confidence(storage, summary.run_id)
    assert cal.total_samples == 1
    assert cal.brier_score is not None
    assert cal.samples[0].confidence == pytest.approx(0.904837, rel=1e-4)

    # Judge confidence capture
    def judge_lp_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "gen-jl-1",
                "model": "z-ai/glm-5.3:free",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "relevance_score": 5,
                                    "groundedness_status": "applicable",
                                    "groundedness_score": 5,
                                    "completeness_score": 5,
                                    "explanations": {
                                        "relevance": "Exact",
                                        "groundedness": "Grounded",
                                        "completeness": "Complete",
                                    },
                                    "overall_summary": "Accurate.",
                                    "flags": {"has_unsupported_claims": False, "has_missing_information": False},
                                    "confidence": 0.91,
                                }
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    j_prov = OpenRouterProvider(
        api_key="sk-or-test",
        default_model="z-ai/glm-5.3:free",
        client=httpx.Client(transport=httpx.MockTransport(judge_lp_handler)),
    )
    j_res = LLMJudge(provider=j_prov).evaluate(
        JudgeInput(question="Q", answer="A", context="C")
    )
    assert isinstance(j_res, JudgeResult)
    assert j_res.confidence == pytest.approx(0.91)
    stored_judge = storage.persist_judge_evaluation(
        JudgeInput(question="Q", answer="A", context="C"), j_res
    )
    j_cal = analyze_persisted_run_confidence(storage, stored_judge.run_id)
    assert j_cal.total_samples == 1
    assert j_cal.samples[0].confidence == pytest.approx(0.91)

    # Structural metamorphic checks catch antonym flips & dropped numeric codes
    antonym = compute_structural_consistency(
        "HTTP 201 Created means the request succeeded.",
        "HTTP 201 Deleted means the request failed.",
    )
    assert antonym["contradiction"] is True
    assert antonym["cosine"] > 0.0
    assert antonym["concept_recall"] is not None

    dropped_num = compute_structural_consistency(
        "Status 201 means created.",
        "Status means created.",
    )
    assert dropped_num["dropped_numbers"] == ["201"]
