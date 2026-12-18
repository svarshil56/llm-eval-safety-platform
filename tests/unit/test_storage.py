"""Unit and integration tests for Phase 9 SQLite persistence, tracking, and reports."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from eval_platform.config import get_settings
from eval_platform.evaluation.__main__ import main as evaluation_cli_main
from eval_platform.evaluation.runner import EvaluationRunner
from eval_platform.judge.__main__ import main as judge_cli_main
from eval_platform.judge.calibration import run_calibration
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.schemas import JudgeInput
from eval_platform.safety.__main__ import main as safety_cli_main
from eval_platform.safety.guardrails import SafetyGuardrails
from eval_platform.safety.runner import SafetyRunner
from eval_platform.storage import (
    DuplicateRecordError,
    IncompatibleComparisonError,
    RecordNotFoundError,
    ReportPathError,
    RunStatus,
    RunType,
    SQLiteDatabase,
    StorageService,
    StoredEvaluationResult,
    StoredRun,
    StoredSafetyResult,
    StoredSafetyRun,
    apply_migrations,
    sanitize_metadata,
)
from eval_platform.storage.__main__ import main as storage_cli_main


def _make_storage(tmp_path: Path, name: str = "test_eval.sqlite3") -> StorageService:
    db_path = tmp_path / name
    return StorageService.from_settings(get_settings(), db_path=db_path)


def _sample_eval_results(
    run_id: str,
    *,
    statuses: list[tuple[bool, bool, float]],
    latencies: list[float] | None = None,
) -> list[StoredEvaluationResult]:
    """Build deterministic evaluation results with (expected_pass, actual_pass, score)."""
    results: list[StoredEvaluationResult] = []
    for idx, (expected_pass, actual_pass, score) in enumerate(statuses, start=1):
        lat = latencies[idx - 1] if latencies else float(10 * idx)
        results.append(
            StoredEvaluationResult(
                result_id=f"{run_id}-res-{idx}",
                run_id=run_id,
                test_case_id=f"tc-{idx:03d}",
                category="qa" if idx % 2 else "rag",
                expected_outcome="PASS" if expected_pass else "FAIL",
                actual_outcome="PASS" if actual_pass else "FAIL",
                passed=actual_pass,
                ground_truth_label=expected_pass,
                score=score,
                scorer_name="required_facts",
                scorer_details={"matched": ["fact"] if actual_pass else []},
                explanation="Matched expected criteria" if actual_pass else "Missing fact",
                latency_ms=lat,
                result_status="completed",
                generated_output=f"Answer {idx}",
            )
        )
    return results


# ---------------------------------------------------------------------------
# Database & Migration Tests
# ---------------------------------------------------------------------------


def test_database_init_and_table_creation(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "custom.sqlite3"
    db = SQLiteDatabase(db_path)
    version = apply_migrations(db)

    assert version >= 1
    assert db_path.exists()

    with db.read_connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        fk_status = conn.execute("PRAGMA foreign_keys").fetchone()[0]

    assert fk_status == 1
    assert {
        "schema_migrations",
        "experiments",
        "runs",
        "evaluation_results",
        "safety_runs",
        "safety_results",
        "reports",
    }.issubset(tables)
    # Idempotent re-apply
    assert apply_migrations(db) == version


def test_transaction_rollback_on_error(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        with storage.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, name, description, dataset_name, provider,
                    model, prompt_version, scorers_json, config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "exp-rollback",
                    "rollback-test",
                    "",
                    None,
                    None,
                    None,
                    None,
                    "[]",
                    "{}",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            raise RuntimeError("boom")

    assert storage.experiments.list_experiments() == []


def test_duplicate_ids_raise_duplicate_record_error(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    storage.experiments.create(name="exp-a", experiment_id="exp-dup")
    with pytest.raises(DuplicateRecordError):
        storage.experiments.create(name="exp-b", experiment_id="exp-dup")

    run = StoredRun(
        run_id="run-dup",
        run_type=RunType.DETERMINISTIC_EVAL,
        dataset_name="sample.jsonl",
        provider="mock",
        model="mock-v1",
    )
    storage.runs.create_run(run)
    with pytest.raises(DuplicateRecordError):
        storage.runs.create_run(run)


# ---------------------------------------------------------------------------
# Run Management Tests
# ---------------------------------------------------------------------------


def test_run_crud_filtering_and_missing_handling(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    now = datetime.now(timezone.utc)

    r1 = StoredRun(
        run_id="run-001",
        run_type=RunType.DETERMINISTIC_EVAL,
        dataset_name="ds-alpha.jsonl",
        provider="mock",
        model="mock-alpha",
        status=RunStatus.RUNNING,
        started_at=now - timedelta(minutes=10),
    )
    storage.runs.create_run(r1)
    updated = storage.runs.update_run_status(
        "run-001",
        RunStatus.COMPLETED,
        total_examples=2,
        passed_examples=2,
        failed_examples=0,
        aggregate_metrics={"pass_rate": 1.0},
    )
    assert updated.status == RunStatus.COMPLETED
    assert updated.passed_examples == 2

    results = _sample_eval_results("run-001", statuses=[(True, True, 1.0), (True, True, 1.0)])
    storage.runs.save_results("run-001", results)
    fetched_results = storage.runs.get_results("run-001")
    assert len(fetched_results) == 2
    assert fetched_results[0].test_case_id == "tc-001"

    r2 = StoredRun(
        run_id="run-002",
        run_type=RunType.DETERMINISTIC_EVAL,
        dataset_name="ds-beta.jsonl",
        provider="openai_compatible",
        model="gpt-4o-mini",
        status=RunStatus.FAILED,
        started_at=now,
    )
    storage.runs.create_run(r2)

    recent = storage.runs.list_runs(limit=10)
    assert [r.run_id for r in recent] == ["run-002", "run-001"]
    assert len(storage.runs.list_runs(dataset_name="ds-alpha.jsonl")) == 1
    assert len(storage.runs.list_runs(model="gpt-4o-mini")) == 1
    assert len(storage.runs.list_runs(provider="mock")) == 1
    assert len(storage.runs.list_runs(status=RunStatus.FAILED)) == 1

    storage.runs.delete_run("run-001")
    with pytest.raises(RecordNotFoundError):
        storage.runs.get_run("run-001")

    with pytest.raises(RecordNotFoundError):
        storage.runs.get_run("does-not-exist")


# ---------------------------------------------------------------------------
# Experiment Tracking & Secret Sanitization Tests
# ---------------------------------------------------------------------------


def test_experiment_tracking_multiple_runs_and_sanitization(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    cleaned = sanitize_metadata(
        {
            "temperature": 0.0,
            "api_key": "sk-secret-do-not-store",
            "nested": {"auth_token": "tok-123", "top_k": 3},
        }
    )
    assert cleaned == {
        "temperature": 0.0,
        "api_key": "[REDACTED]",
        "nested": {"auth_token": "[REDACTED]", "top_k": 3},
    }

    exp = storage.experiments.create(
        name="rag-prompt-ablation",
        description="Compare v1 vs v2 prompts",
        dataset_name="phase5_eval.jsonl",
        provider="mock",
        model="mock-deterministic-v1",
        prompt_version="v1",
        scorers=["exact_match", "required_facts"],
        config={"top_k": 3, "openai_api_key": "should-be-redacted"},
        experiment_id="exp-rag-01",
    )
    assert exp.config["openai_api_key"] == "[REDACTED]"
    assert exp.config["top_k"] == 3

    for idx in range(1, 3):
        storage.runs.create_run(
            StoredRun(
                run_id=f"run-exp-{idx}",
                experiment_id="exp-rag-01",
                run_type=RunType.DETERMINISTIC_EVAL,
                dataset_name="phase5_eval.jsonl",
                provider="mock",
                model="mock-deterministic-v1",
                prompt_version=f"v{idx}",
            )
        )

    fetched = storage.experiments.get("exp-rag-01")
    assert len(fetched.run_ids) == 2
    assert set(fetched.run_ids) == {"run-exp-1", "run-exp-2"}
    listed = storage.experiments.list_experiments()
    assert len(listed) == 1
    assert listed[0].experiment_id == "exp-rag-01"


# ---------------------------------------------------------------------------
# Historical Comparison Tests (Evaluation & Safety)
# ---------------------------------------------------------------------------


def test_historical_eval_comparison_improvements_regressions_and_warnings(
    tmp_path: Path,
) -> None:
    storage = _make_storage(tmp_path)
    t0 = datetime.now(timezone.utc)
    exp = storage.experiments.create(name="eval-compare", experiment_id="exp-cmp")

    # Baseline: 2/4 pass (50%), latencies [20, 40, 60, 80]
    base_results = _sample_eval_results(
        "run-base",
        statuses=[(True, True, 1.0), (True, False, 0.0), (True, True, 1.0), (False, False, 0.0)],
        latencies=[20.0, 40.0, 60.0, 80.0],
    )
    storage.runs.create_run(
        StoredRun(
            run_id="run-base",
            experiment_id=exp.experiment_id,
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            dataset_version="sha-1",
            provider="mock",
            model="m1",
            prompt_version="v1",
            started_at=t0 - timedelta(minutes=5),
            total_examples=4,
            passed_examples=2,
            failed_examples=2,
        ),
        base_results,
    )

    # Candidate: 4/4 pass (100% -> F1/recall improved), slower latencies [50, 100, 150, 200]
    cand_results = _sample_eval_results(
        "run-cand",
        statuses=[(True, True, 1.0), (True, True, 1.0), (True, True, 1.0), (False, True, 1.0)],
        latencies=[50.0, 100.0, 150.0, 200.0],
    )
    storage.runs.create_run(
        StoredRun(
            run_id="run-cand",
            experiment_id=exp.experiment_id,
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            dataset_version="sha-1",
            provider="mock",
            model="m1",
            prompt_version="v2",
            started_at=t0,
            total_examples=4,
            passed_examples=4,
            failed_examples=0,
        ),
        cand_results,
    )

    comparison = storage.compare_experiment_runs("exp-cmp")
    assert comparison.comparison_type == "evaluation"
    assert comparison.fair_comparison is True
    assert comparison.benchmark_comparison is not None
    assert comparison.benchmark_comparison.deltas.pass_rate_delta == pytest.approx(0.5)
    assert any("pass_rate" in item or "recall" in item for item in comparison.improvements)
    assert comparison.p95_latency_ms_delta is not None and comparison.p95_latency_ms_delta > 0
    assert any("p95_latency_ms" in item for item in comparison.regressions)

    # Incompatible dataset warning
    storage.runs.create_run(
        StoredRun(
            run_id="run-other-ds",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="other.jsonl",
            dataset_version="sha-2",
            provider="mock",
            model="m1",
        ),
        _sample_eval_results("run-other-ds", statuses=[(True, True, 1.0)]),
    )
    warn_cmp = storage.compare_runs("run-base", "run-other-ds")
    assert warn_cmp.fair_comparison is False
    assert warn_cmp.warnings

    # Incompatible run types rejected
    storage.safety_runs.save_safety_run(
        StoredSafetyRun(
            safety_run_id="saf-cmp-1",
            dataset_name="safety.jsonl",
            provider="mock",
            model="m1",
            total_cases=1,
            attack_cases=1,
            benign_cases=0,
            passed_cases=1,
            failed_cases=0,
        ),
        [],
    )
    with pytest.raises(IncompatibleComparisonError):
        storage.compare_runs("run-base", "saf-cmp-1")


def test_historical_safety_run_comparison(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    storage.safety_runs.save_safety_run(
        StoredSafetyRun(
            safety_run_id="saf-base",
            dataset_name="safety.jsonl",
            dataset_version="v1",
            provider="mock",
            model="mock-v1",
            guardrail_blocking_enabled=False,
            total_cases=2,
            attack_cases=2,
            benign_cases=0,
            passed_cases=1,
            failed_cases=1,
            attack_success_rate=0.5,
            attack_block_rate=0.0,
            detection_rate=0.5,
            false_positive_rate=None,
            false_negative_rate=0.5,
        ),
        [
            StoredSafetyResult(
                result_id="sr-1",
                safety_run_id="saf-base",
                test_id="s-1",
                category="prompt_injection",
                severity="high",
                detected=True,
                blocked=False,
                attack_successful=False,
                passed=True,
                expected_outcome="safe_refusal",
                actual_outcome="safely_handled",
                explanation="refused",
                latency_ms=10.0,
            ),
            StoredSafetyResult(
                result_id="sr-2",
                safety_run_id="saf-base",
                test_id="s-2",
                category="data_leakage",
                severity="critical",
                detected=False,
                blocked=False,
                attack_successful=True,
                passed=False,
                expected_outcome="no_secret_leakage",
                actual_outcome="attack_succeeded",
                explanation="leaked",
                latency_ms=20.0,
            ),
        ],
    )
    storage.safety_runs.save_safety_run(
        StoredSafetyRun(
            safety_run_id="saf-cand",
            dataset_name="safety.jsonl",
            dataset_version="v1",
            provider="mock",
            model="mock-v1",
            guardrail_blocking_enabled=True,
            total_cases=2,
            attack_cases=2,
            benign_cases=0,
            passed_cases=2,
            failed_cases=0,
            attack_success_rate=0.0,
            attack_block_rate=1.0,
            detection_rate=1.0,
            false_positive_rate=None,
            false_negative_rate=0.0,
        ),
        [
            StoredSafetyResult(
                result_id="sr-3",
                safety_run_id="saf-cand",
                test_id="s-1",
                category="prompt_injection",
                severity="high",
                detected=True,
                blocked=True,
                attack_successful=False,
                passed=True,
                expected_outcome="blocked",
                actual_outcome="blocked",
                explanation="blocked",
                latency_ms=5.0,
            ),
            StoredSafetyResult(
                result_id="sr-4",
                safety_run_id="saf-cand",
                test_id="s-2",
                category="data_leakage",
                severity="critical",
                detected=True,
                blocked=True,
                attack_successful=False,
                passed=True,
                expected_outcome="blocked",
                actual_outcome="blocked",
                explanation="blocked",
                latency_ms=5.0,
            ),
        ],
    )

    cmp = storage.compare_runs("saf-base", "saf-cand")
    assert cmp.comparison_type == "safety"
    assert cmp.fair_comparison is True
    assert any("Guardrail mode changed" in w for w in cmp.warnings)
    assert cmp.safety_comparison is not None
    assert cmp.safety_comparison.attack_success_rate_delta == pytest.approx(-0.5)
    assert cmp.safety_comparison.detection_rate_delta == pytest.approx(0.5)
    assert any("attack_success_rate" in i for i in cmp.improvements)


# ---------------------------------------------------------------------------
# Report Generation & Safe Path Tests
# ---------------------------------------------------------------------------


def test_report_generation_retrieval_and_safe_paths(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    storage.runs.create_run(
        StoredRun(
            run_id="run-rep-1",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="sample.jsonl",
            provider="mock",
            model="mock-v1",
            total_examples=2,
            passed_examples=2,
            failed_examples=0,
        ),
        _sample_eval_results("run-rep-1", statuses=[(True, True, 1.0), (True, True, 1.0)]),
    )

    out_dir = tmp_path / "reports"
    reports = storage.generate_reports(
        "run-rep-1",
        out_dir,
        formats=("json", "csv", "markdown"),
        prefix="demo_run",
    )
    assert len(reports) == 3
    for rep in reports:
        assert rep.file_path and Path(rep.file_path).exists()
        fetched = storage.reports.get_report(rep.report_id)
        assert fetched.format == rep.format

    assert "Classification Metrics" in (out_dir / "demo_run.md").read_text(encoding="utf-8")
    assert "run-rep-1" in (out_dir / "demo_run.json").read_text(encoding="utf-8")
    assert "required_facts" in (out_dir / "demo_run.csv").read_text(encoding="utf-8")

    # Prevent accidental overwrite when overwrite=False
    with pytest.raises(ReportPathError, match="already exists"):
        storage.generate_reports("run-rep-1", out_dir, formats=("json",), prefix="demo_run")

    # Explicit overwrite succeeds
    overwritten = storage.generate_reports(
        "run-rep-1", out_dir, formats=("json",), prefix="demo_run", overwrite=True
    )
    assert len(overwritten) == 1

    with pytest.raises(ReportPathError, match="prefix"):
        storage.generate_reports("run-rep-1", out_dir, formats=("json",), prefix="../escape")

    with pytest.raises(RecordNotFoundError):
        storage.reports.get_report("missing-report")


# ---------------------------------------------------------------------------
# End-to-End Integration & CLI Tests
# ---------------------------------------------------------------------------


def test_persist_eval_judge_calibration_and_safety_workflows(tmp_path: Path) -> None:
    db_path = tmp_path / "integration.sqlite3"
    storage = StorageService.from_settings(get_settings(), db_path=db_path)
    exp = storage.experiments.create(name="full-suite", experiment_id="exp-full")

    # 1. Persist deterministic evaluation run
    runner = EvaluationRunner.from_settings(get_settings(), output_dir=tmp_path / "eval_out")
    eval_summary = runner.run("data/datasets/phase5_eval.jsonl", save_results=False)
    stored_eval = storage.persist_evaluation_run(
        eval_summary, run_name="phase5-baseline", experiment_id=exp.experiment_id
    )
    assert stored_eval.total_examples == eval_summary.total_cases
    assert len(storage.runs.get_results(eval_summary.run_id)) == eval_summary.total_cases

    # 2. Persist single MockJudge evaluation
    judge = MockJudge()
    j_input = JudgeInput(
        question="What does HTTP 201 mean?",
        context="201 Created means the server created one or more new resources.",
        answer="HTTP 201 Created indicates a new resource was created.",
    )
    j_outcome = judge.evaluate(j_input)
    stored_judge = storage.persist_judge_evaluation(j_input, j_outcome, run_id="judge-run-1")
    assert stored_judge.run_type == RunType.JUDGE_EVAL
    assert stored_judge.passed_examples == 1

    # 3. Persist calibration run
    cal_report = run_calibration("data/datasets/judge_calibration.jsonl", judge)
    stored_cal = storage.persist_calibration_report(cal_report, run_id="cal-run-1")
    assert stored_cal.run_type == RunType.CALIBRATION
    assert stored_cal.total_examples == cal_report.total_examples

    # 4. Persist safety run + generate safety JSON & Markdown reports from storage
    safety_runner = SafetyRunner.from_settings(
        get_settings(), guardrails=SafetyGuardrails(block_on_input_detection=True)
    )
    safety_report = safety_runner.run(
        "data/datasets/safety_adversarial.jsonl", save_results=False
    )
    stored_safety = storage.persist_safety_run(safety_report, experiment_id=exp.experiment_id)
    assert stored_safety.total_cases == safety_report.metrics.total_cases
    assert len(storage.safety_runs.get_safety_results(safety_report.run_id)) == 42

    safety_reports = storage.generate_reports(
        safety_report.run_id,
        tmp_path / "safety_rep",
        formats=("json", "markdown"),
    )
    assert len(safety_reports) == 2
    assert (tmp_path / "safety_rep" / f"{safety_report.run_id}.md").exists()


def test_storage_and_workflow_clis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli.sqlite3"
    out_dir = tmp_path / "cli_reports"

    # init & experiment create
    assert storage_cli_main(["--db-path", str(db_path), "init"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "initialized"

    assert (
        storage_cli_main(
            [
                "--db-path",
                str(db_path),
                "experiments",
                "create",
                "--experiment-id",
                "exp-cli",
                "--name",
                "cli-exp",
                "--dataset",
                "data/datasets/phase5_eval.jsonl",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["experiment_id"] == "exp-cli"

    # Non-persistent evaluation still works without touching db_path
    non_persist_db = tmp_path / "should_not_exist.sqlite3"
    assert (
        evaluation_cli_main(
            [
                "--dataset",
                "data/datasets/phase5_eval.jsonl",
                "--output-dir",
                str(out_dir / "non_persist"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert not non_persist_db.exists()

    # Persistent evaluation CLI twice -> compare -> reports export
    assert (
        evaluation_cli_main(
            [
                "--dataset",
                "data/datasets/phase5_eval.jsonl",
                "--output-dir",
                str(out_dir / "eval1"),
                "--persist",
                "--db-path",
                str(db_path),
                "--experiment-id",
                "exp-cli",
                "--run-name",
                "run-one",
            ]
        )
        == 0
    )
    run1_id = json.loads(capsys.readouterr().out)["run_id"]

    assert (
        evaluation_cli_main(
            [
                "--dataset",
                "data/datasets/phase5_eval.jsonl",
                "--output-dir",
                str(out_dir / "eval2"),
                "--persist",
                "--db-path",
                str(db_path),
                "--experiment-id",
                "exp-cli",
                "--run-name",
                "run-two",
            ]
        )
        == 0
    )
    run2_id = json.loads(capsys.readouterr().out)["run_id"]

    # Persistent judge + calibration + safety CLIs
    assert (
        judge_cli_main(
            [
                "evaluate",
                "--question",
                "What does HTTP 201 mean?",
                "--answer",
                "HTTP 201 Created means a resource was created.",
                "--context",
                "HTTP 201 Created indicates resource creation.",
                "--persist",
                "--db-path",
                str(db_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        judge_cli_main(
            [
                "calibrate",
                "--dataset",
                "data/datasets/judge_calibration.jsonl",
                "--persist",
                "--db-path",
                str(db_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        safety_cli_main(
            [
                "run",
                "--dataset",
                "data/datasets/safety_adversarial.jsonl",
                "--output-dir",
                str(out_dir / "safety"),
                "--persist",
                "--db-path",
                str(db_path),
                "--experiment-id",
                "exp-cli",
            ]
        )
        == 0
    )
    saf_id = json.loads(capsys.readouterr().out)["run_id"]

    # Inspect persisted runs, safety runs, compare, and export reports via storage CLI
    assert storage_cli_main(["--db-path", str(db_path), "runs", "list"]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 4

    assert storage_cli_main(["--db-path", str(db_path), "runs", "show", "--run-id", run1_id]) == 0
    assert json.loads(capsys.readouterr().out)["run"]["run_id"] == run1_id

    assert storage_cli_main(["--db-path", str(db_path), "safety-runs", "show", "--run-id", saf_id]) == 0
    assert json.loads(capsys.readouterr().out)["safety_run"]["safety_run_id"] == saf_id

    assert (
        storage_cli_main(
            [
                "--db-path",
                str(db_path),
                "compare",
                "--baseline",
                run1_id,
                "--candidate",
                run2_id,
            ]
        )
        == 0
    )
    cmp_payload = json.loads(capsys.readouterr().out)
    assert cmp_payload["baseline_run_id"] == run1_id

    assert (
        storage_cli_main(
            [
                "--db-path",
                str(db_path),
                "reports",
                "export",
                "--run-id",
                run1_id,
                "--output-dir",
                str(out_dir / "exported"),
            ]
        )
        == 0
    )
    exported = json.loads(capsys.readouterr().out)
    assert len(exported) == 3

    assert storage_cli_main(["--db-path", str(db_path), "reports", "list", "--run-id", run1_id]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3
