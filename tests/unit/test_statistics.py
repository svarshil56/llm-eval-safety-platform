"""Unit and integration tests for Phase 3 statistical rigor (bootstrap CIs, McNemar, repeated runs)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import create_app
from eval_platform.config import Settings
from eval_platform.evaluation import EvaluationRunner, run_repeated_evaluation
from eval_platform.intelligence import RegressionDecision, RegressionThresholds, run_regression_analysis
from eval_platform.metrics import (
    compute_accuracy_ci,
    compute_f1_ci,
    compute_pass_rate_ci,
    mcnemar_significance,
)
from eval_platform.storage import (
    RunType,
    StorageService,
    StoredEvaluationResult,
    StoredRun,
)


def test_bootstrap_cis_and_undefined_edge_cases() -> None:
    assert compute_pass_rate_ci([]) is None
    assert compute_accuracy_ci([], []) is None
    assert compute_f1_ci([], []) is None
    # Constant all-negative pairs -> TP+FP+FN == 0 across all resamples -> None
    assert compute_f1_ci([False, False, False], [False, False, False]) is None

    pr_ci = compute_pass_rate_ci([True] * 17 + [False] * 3, n_bootstrap=500, seed=42)
    assert pr_ci is not None
    assert 0.0 <= pr_ci.lower <= 0.85 <= pr_ci.upper <= 1.0

    acc_ci = compute_accuracy_ci([True] * 15 + [False] * 5, [True] * 14 + [False] * 6)
    f1_ci = compute_f1_ci([True] * 15 + [False] * 5, [True] * 14 + [False] * 6)
    assert acc_ci is not None and acc_ci.lower <= acc_ci.upper
    assert f1_ci is not None and f1_ci.lower <= f1_ci.upper


def test_mcnemar_significance_and_regression_gate(tmp_path: Path) -> None:
    # 0 discordant pairs -> undefined p_value
    empty_sig = mcnemar_significance(0, 0)
    assert empty_sig.p_value is None
    assert empty_sig.significant is None

    # Small sample: 1 newly failing out of 20 -> p = 1.0 (not significant)
    small_sig = mcnemar_significance(1, 0, alpha=0.05)
    assert small_sig.p_value == 1.0
    assert small_sig.significant is False

    # Larger sample: 8 newly failing vs 0 fixed -> p = 2 * 0.5^8 = 0.0078125 < 0.05 (significant)
    big_sig = mcnemar_significance(8, 0, alpha=0.05)
    assert big_sig.p_value is not None and big_sig.p_value < 0.01
    assert big_sig.significant is True

    storage = StorageService.from_settings(Settings(_env_file=None), db_path=tmp_path / "sig.sqlite3")
    base_res = [
        StoredEvaluationResult(
            result_id=f"b::{i}",
            run_id="b",
            test_case_id=f"tc-{i}",
            expected_outcome="PASS",
            actual_outcome="PASS",
            passed=True,
            score=1.0,
            latency_ms=5.0,
        )
        for i in range(10)
    ]
    storage.runs.create_run(
        StoredRun(
            run_id="b",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            provider="mock",
            model="m1",
            total_examples=10,
            passed_examples=10,
            failed_examples=0,
        ),
        base_res,
    )

    # Candidate with 1 drop -> under require_statistical_significance=True emits REVIEW instead of FAIL
    cand1_res = [
        StoredEvaluationResult(
            result_id=f"c1::{i}",
            run_id="c1",
            test_case_id=f"tc-{i}",
            expected_outcome="PASS",
            actual_outcome="FAIL" if i == 0 else "PASS",
            passed=(i != 0),
            score=0.0 if i == 0 else 1.0,
            latency_ms=5.0,
        )
        for i in range(10)
    ]
    storage.runs.create_run(
        StoredRun(
            run_id="c1",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            provider="mock",
            model="m2",
            total_examples=10,
            passed_examples=9,
            failed_examples=1,
        ),
        cand1_res,
    )
    rev_rep = run_regression_analysis(
        storage,
        "b",
        "c1",
        thresholds=RegressionThresholds(require_statistical_significance=True),
    )
    assert rev_rep.decision == RegressionDecision.REVIEW
    assert rev_rep.significance is not None and rev_rep.significance.significant is False

    # Candidate with 8 drops -> statistically significant -> emits FAIL even with significance required
    cand8_res = [
        StoredEvaluationResult(
            result_id=f"c8::{i}",
            run_id="c8",
            test_case_id=f"tc-{i}",
            expected_outcome="PASS",
            actual_outcome="FAIL" if i < 8 else "PASS",
            passed=(i >= 8),
            score=0.0 if i < 8 else 1.0,
            latency_ms=5.0,
        )
        for i in range(10)
    ]
    storage.runs.create_run(
        StoredRun(
            run_id="c8",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            provider="mock",
            model="m3",
            total_examples=10,
            passed_examples=2,
            failed_examples=8,
        ),
        cand8_res,
    )
    fail_rep = run_regression_analysis(
        storage,
        "b",
        "c8",
        thresholds=RegressionThresholds(require_statistical_significance=True),
    )
    assert fail_rep.decision == RegressionDecision.FAIL
    assert fail_rep.significance is not None and fail_rep.significance.significant is True


def test_repeated_runs_and_api_endpoint() -> None:
    runner = EvaluationRunner.from_settings(Settings(_env_file=None, provider_mode="mock"))
    rep = run_repeated_evaluation(runner, "data/datasets/sample_eval.jsonl", repeats=3)
    assert rep.repeats == 3
    assert len(rep.runs) == 3
    assert rep.pass_rate_std == 0.0  # Deterministic mock has zero variance
    assert rep.flaky_case_ids == []
    assert rep.pass_rate_ci is not None

    with TestClient(create_app()) as client:
        resp = client.post(
            "/api/evaluations/repeated",
            json={"dataset_name": "sample_eval.jsonl", "provider_mode": "mock", "repeats": 3},
        )
        assert resp.status_code == 200
        assert resp.json()["repeated_summary"]["repeats"] == 3
