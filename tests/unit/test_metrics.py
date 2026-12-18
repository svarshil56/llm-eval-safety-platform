"""Unit and integration tests for metrics, latency, calibration summary, benchmark comparison, and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from eval_platform.config import Settings
from eval_platform.evaluation import EvaluationRunner
from eval_platform.judge import MockJudge, run_calibration
from eval_platform.judge.schemas import CalibrationItemResult, CalibrationReport, JudgeEvaluationMethod
from eval_platform.metrics import (
    EvaluationRecord,
    MetricsInputError,
    RecordOutcomeStatus,
    RunMetadata,
    build_metrics_report,
    compare_benchmarks,
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_latency_stats,
    export_metrics_reports,
    load_metrics_input,
    records_from_run_summary,
    summarize_calibration,
)
from eval_platform.metrics.__main__ import main as metrics_cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_DIR = REPO_ROOT / "data" / "knowledge_base"
PHASE5_DATASET = REPO_ROOT / "data" / "datasets" / "phase5_eval.jsonl"
CAL_DATASET = REPO_ROOT / "data" / "datasets" / "judge_calibration.jsonl"


def _rec(
    cid: str,
    *,
    expected: bool | None = True,
    predicted: bool | None = True,
    status: RecordOutcomeStatus = RecordOutcomeStatus.COMPLETED,
    scorer: str | None = "exact_match",
    dataset: str | None = "ds-a",
    latency: float | None = 10.0,
    score: float | None = 1.0,
) -> EvaluationRecord:
    return EvaluationRecord(
        run_id="run-1",
        test_case_id=cid,
        dataset_name=dataset,
        dataset_version="v1",
        scorer_name=scorer,
        status=status,
        predicted_passed=predicted if status == RecordOutcomeStatus.COMPLETED else None,
        expected_passed=expected,
        score=score if status == RecordOutcomeStatus.COMPLETED else None,
        latency_ms=latency,
        provider="mock",
        model="mock-default",
        prompt_version="v1",
    )


def test_classification_confusion_matrix_and_standard_metrics() -> None:
    expected = [True, True, True, False, False, False]
    predicted = [True, True, False, True, False, False]
    # TP=2, FN=1, FP=1, TN=2
    cm = compute_confusion_matrix(expected, predicted)
    assert (cm.tp, cm.tn, cm.fp, cm.fn) == (2, 2, 1, 1)

    metrics = compute_classification_metrics(expected, predicted)
    assert metrics.labeled_examples == 6
    assert metrics.precision == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.recall == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.f1_score == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.accuracy == pytest.approx(4 / 6, abs=1e-4)
    assert metrics.specificity == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.undefined_reasons == []


def test_classification_zero_denominators_empty_all_pos_and_all_neg() -> None:
    empty = compute_classification_metrics([], [])
    assert empty.labeled_examples == 0
    assert empty.precision is None
    assert empty.recall is None
    assert empty.f1_score is None
    assert empty.accuracy is None
    assert empty.specificity is None
    assert len(empty.undefined_reasons) == 1

    # All-positive ground truth, all predicted positive -> TN=0, FP=0 -> specificity undefined
    all_pos = compute_classification_metrics([True, True], [True, True])
    assert all_pos.precision == 1.0
    assert all_pos.recall == 1.0
    assert all_pos.f1_score == 1.0
    assert all_pos.accuracy == 1.0
    assert all_pos.specificity is None

    # All-negative ground truth, all predicted negative -> TP=0, FP=0, FN=0 -> P/R/F1 undefined
    all_neg = compute_classification_metrics([False, False], [False, False])
    assert all_neg.precision is None
    assert all_neg.recall is None
    assert all_neg.f1_score is None
    assert all_neg.accuracy == 1.0
    assert all_neg.specificity == 1.0

    # TP=0, FP=1, FN=1, TN=0 -> precision=0, recall=0, f1 undefined (0+0)
    all_wrong = compute_classification_metrics([True, False], [False, True])
    assert all_wrong.precision == 0.0
    assert all_wrong.recall == 0.0
    assert all_wrong.f1_score is None


def test_aggregation_overall_per_scorer_per_dataset_excluded_and_missing_meta() -> None:
    records = [
        _rec("1", expected=True, predicted=True, scorer="exact_match", dataset="ds-1", latency=10.0),
        _rec("2", expected=False, predicted=False, scorer="exact_match", dataset="ds-1", latency=20.0, score=0.0),
        _rec("3", expected=None, predicted=True, scorer="required_facts", dataset="ds-2", latency=30.0),
        _rec("4", expected=True, predicted=None, status=RecordOutcomeStatus.EXECUTION_ERROR, scorer=None, dataset=None, latency=None),
        _rec("5", expected=True, predicted=None, status=RecordOutcomeStatus.SKIPPED, scorer="required_facts", dataset="ds-2", latency=None),
    ]

    report = build_metrics_report(records)

    assert report.overall.total_examples == 5
    assert report.overall.completed_examples == 3
    assert report.overall.passed_examples == 2
    assert report.overall.failed_examples == 1
    assert report.overall.errored_examples == 1
    assert report.overall.skipped_examples == 1
    assert report.overall.unlabeled_completed_examples == 1
    assert report.overall.excluded_from_classification == 3
    assert report.overall.pass_rate == pytest.approx(2 / 3, abs=1e-4)
    assert report.overall.classification.labeled_examples == 2
    assert report.overall.classification.confusion_matrix.tp == 1
    assert report.overall.classification.confusion_matrix.tn == 1
    assert report.overall.classification.accuracy == 1.0

    assert set(report.by_scorer.keys()) == {"exact_match", "required_facts", "unknown"}
    assert report.by_scorer["exact_match"].classification.labeled_examples == 2
    assert set(report.by_dataset.keys()) == {"ds-1", "ds-2", "unknown"}
    assert report.metadata.provider == "mock"
    assert report.metadata.dataset_name is None  # Multiple datasets -> not fabricated
    assert any("Excluded" in w for w in report.warnings)


def test_calibration_metrics_summary_and_empty_comparable() -> None:
    cal_report = run_calibration(CAL_DATASET, MockJudge(), disagreement_threshold=2)
    summary = summarize_calibration(cal_report)

    assert summary.total_examples == 110
    assert summary.evaluated_examples == 110
    assert summary.comparable_groundedness_examples == 87
    assert summary.not_applicable_groundedness_examples == 23
    assert summary.dimensions["relevance"].mae == cal_report.relevance_mae
    assert summary.dimensions["relevance"].cohens_kappa == cal_report.relevance_cohens_kappa
    assert summary.dimensions["relevance"].spearman_correlation == cal_report.relevance_spearman
    assert summary.dimensions["groundedness"].comparable_count == 87
    assert summary.dimensions["groundedness"].not_applicable_count == 23
    assert summary.dimensions["groundedness"].mae == cal_report.groundedness_mae
    assert summary.dimensions["completeness"].exact_agreements == cal_report.completeness_exact_agreements
    assert summary.overall_exact_agreement_rate is not None

    empty_cal = CalibrationReport(
        dataset_path="empty.jsonl",
        evaluation_method=JudgeEvaluationMethod.MOCK_JUDGE,
        judge_model="mock-judge",
        disagreement_threshold=2,
        total_examples=1,
        evaluated_examples=0,
        failed_examples=1,
        groundedness_comparable_count=0,
        relevance_exact_agreements=0,
        groundedness_exact_agreements=0,
        completeness_exact_agreements=0,
        limitations_notice="Notice",
        items=[
            CalibrationItemResult(
                id="err-1",
                question="Q",
                status="error",
                human_relevance_score=5,
                human_groundedness_score=None,
                groundedness_comparable=False,
                human_completeness_score=5,
                human_rationale="R",
                error="provider_error",
            )
        ],
    )
    empty_summary = summarize_calibration(empty_cal)
    assert empty_summary.evaluated_examples == 0
    assert empty_summary.overall_exact_agreement_rate is None
    assert empty_summary.dimensions["groundedness"].mae is None


def test_latency_stats_calculations_and_missing_values() -> None:
    stats = compute_latency_stats([10.0, None, 20.0, 30.0, 40.0, 100.0])
    assert stats.sample_count == 5
    assert stats.missing_count == 1
    assert stats.min_ms == 10.0
    assert stats.max_ms == 100.0
    assert stats.mean_ms == 40.0
    assert stats.median_ms == 30.0
    # 95th percentile on [10, 20, 30, 40, 100] -> idx = 0.95 * 4 = 3.8 -> 40 + 0.8*60 = 88.0
    assert stats.p95_ms == 88.0

    all_missing = compute_latency_stats([None, None])
    assert all_missing.sample_count == 0
    assert all_missing.missing_count == 2
    assert all_missing.mean_ms is None
    assert all_missing.p95_ms is None

    with pytest.raises(ValueError):
        compute_latency_stats([-1.0])


def test_benchmark_comparison_deltas_and_mismatch_warnings() -> None:
    baseline_records = [
        _rec("1", expected=True, predicted=True, latency=20.0),
        _rec("2", expected=True, predicted=False, latency=40.0, score=0.0),
    ]
    candidate_records = [
        _rec("1", expected=True, predicted=True, latency=10.0),
        _rec("2", expected=True, predicted=True, latency=20.0),
    ]

    b_rep = build_metrics_report(
        baseline_records,
        metadata=RunMetadata(
            run_id="base",
            dataset_name="ds-1",
            dataset_version="v1",
            provider="mock",
            model="m1",
            prompt_version="p1",
            scorers=["exact_match"],
        ),
    )
    c_rep = build_metrics_report(
        candidate_records,
        metadata=RunMetadata(
            run_id="cand",
            dataset_name="ds-1",
            dataset_version="v1",
            provider="mock",
            model="m1",
            prompt_version="p2",
            scorers=["exact_match"],
        ),
    )

    fair_cmp = compare_benchmarks(b_rep, c_rep)
    assert fair_cmp.fair_comparison is True
    assert fair_cmp.deltas.pass_rate_delta == 0.5
    assert fair_cmp.deltas.accuracy_delta == 0.5
    assert fair_cmp.deltas.mean_latency_ms_delta == -15.0

    # Dataset + scorer + missing latency mismatch warnings
    mismatched_rep = build_metrics_report(
        [_rec("1", expected=True, predicted=True, scorer="required_facts", dataset="ds-2", latency=None)],
        metadata=RunMetadata(
            run_id="bad",
            dataset_name="ds-2",
            dataset_version="v2",
            scorers=["required_facts"],
        ),
    )
    unfair_cmp = compare_benchmarks(b_rep, mismatched_rep)
    assert unfair_cmp.fair_comparison is False
    joined_warnings = " ".join(unfair_cmp.warnings).lower()
    assert "dataset mismatch" in joined_warnings
    assert "scorer configuration mismatch" in joined_warnings
    assert "latency delta unavailable" in joined_warnings


def test_reports_export_invalid_inputs_cli_and_end_to_end_integration(
    tmp_path: Path, capsys
) -> None:
    # End-to-end Phase 5 -> Phase 6 -> Phase 7 integration
    settings = Settings(_env_file=None, provider_mode="mock", knowledge_base_dir=KB_DIR)
    runner = EvaluationRunner.from_settings(settings, output_dir=tmp_path)
    summary = runner.run(PHASE5_DATASET, save_results=True, run_id="e2e-p7")

    cal_report = run_calibration(CAL_DATASET, MockJudge())
    cal_path = tmp_path / "cal.json"
    cal_path.write_text(cal_report.model_dump_json(indent=2), encoding="utf-8")

    # Direct library conversion & multi-format export
    records = records_from_run_summary(summary)
    assert len(records) == 17
    report = build_metrics_report(records, calibration=cal_report)
    out_files = export_metrics_reports(report, tmp_path / "exports", prefix="p7_test")
    assert set(out_files.keys()) == {"json", "csv", "markdown"}
    assert json.loads(out_files["json"].read_text(encoding="utf-8"))["overall"]["classification"]["confusion_matrix"]["tp"] == 15
    with out_files["csv"].open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert csv_rows[0]["section"] == "overall"
    md_text = out_files["markdown"].read_text(encoding="utf-8")
    assert "# Evaluation Metrics Report" in md_text
    assert "Judge Calibration Summary" in md_text

    # CLI help check
    with pytest.raises(SystemExit) as help_exc:
        metrics_cli_main(["--help"])
    assert help_exc.value.code == 0
    capsys.readouterr()

    # CLI evaluate on Phase 5 JSONL + Phase 6 calibration
    cli_out_dir = tmp_path / "cli_out"
    assert (
        metrics_cli_main(
            [
                "evaluate",
                "--input",
                str(summary.jsonl_path),
                "--dataset",
                str(PHASE5_DATASET),
                "--calibration",
                str(cal_path),
                "--output-dir",
                str(cli_out_dir),
                "--prefix",
                "run_metrics",
            ]
        )
        == 0
    )
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["overall"]["classification"]["confusion_matrix"]["tp"] == 15
    assert eval_out["overall"]["classification"]["confusion_matrix"]["tn"] == 2
    assert eval_out["overall"]["classification"]["precision"] == 1.0
    assert Path(eval_out["exported_files"]["markdown"]).exists()

    # CLI compare baseline CSV vs candidate JSONL
    assert (
        metrics_cli_main(
            [
                "compare",
                "--baseline",
                str(summary.csv_path),
                "--candidate",
                str(summary.jsonl_path),
                "--baseline-dataset",
                str(PHASE5_DATASET),
                "--candidate-dataset",
                str(PHASE5_DATASET),
                "--output-dir",
                str(cli_out_dir),
            ]
        )
        == 0
    )
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["fair_comparison"] is True
    assert cmp_out["deltas"]["pass_rate_delta"] == 0.0

    # CLI calibration display
    assert metrics_cli_main(["calibration", "--input", str(cal_path)]) == 0
    cal_out = json.loads(capsys.readouterr().out)
    assert cal_out["comparable_groundedness_examples"] == 87

    # Invalid input error handling
    with pytest.raises(FileNotFoundError):
        load_metrics_input(tmp_path / "missing.jsonl")
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("hi", encoding="utf-8")
    with pytest.raises(MetricsInputError):
        load_metrics_input(bad_file)
    assert metrics_cli_main(["evaluate", "--input", str(bad_file)]) == 1
