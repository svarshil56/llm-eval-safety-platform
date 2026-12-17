"""Unit, service-integration, and Streamlit AppTest suite for Phase 10 dashboard."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.config import PAGE_NAMES, ROOT_DIR, build_runtime_settings, discover_dataset_files

APP_MAIN_PATH = ROOT_DIR / "app" / "main.py"
from app.services import (
    available_scorers,
    compare_runs_by_id,
    create_tracked_experiment,
    evaluate_single_judge,
    export_reports_for_run,
    get_run_with_results,
    get_safety_run_with_results,
    list_exportable_runs,
    list_stored_reports,
    list_tracked_experiments,
    list_tracked_runs,
    list_tracked_safety_runs,
    load_overview_metrics,
    read_report_content,
    run_dataset_evaluation,
    run_interactive_evaluation,
    run_judge_calibration_suite,
    run_safety_evaluation,
)
from eval_platform.judge import GroundednessStatus, JudgeResult
from eval_platform.storage import RunType, StorageService, StoredRun


# ---------------------------------------------------------------------------
# Imports, Configuration & Database Handling
# ---------------------------------------------------------------------------


def test_dashboard_module_and_page_imports() -> None:
    modules = [
        "app",
        "app.config",
        "app.main",
        "app.components",
        "app.components.sidebar",
        "app.components.metric_cards",
        "app.components.charts",
        "app.components.tables",
        "app.services",
        "app.pages.overview",
        "app.pages.evaluation",
        "app.pages.judge",
        "app.pages.safety",
        "app.pages.experiments",
        "app.pages.reports",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_empty_database_and_missing_metadata_handled_gracefully(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.sqlite3"
    overview = load_overview_metrics(db_path=db_path)

    assert overview.total_eval_runs == 0
    assert overview.total_evaluated_examples == 0
    assert overview.overall_pass_rate is None
    assert overview.mean_eval_latency_ms is None
    assert overview.total_safety_runs == 0
    assert overview.latest_run_status is None
    assert overview.recent_runs == []

    # Add a minimal run with missing optional metadata (no model, no latency, no F1)
    storage = StorageService.from_settings(build_runtime_settings(db_path=db_path))
    storage.runs.create_run(
        StoredRun(
            run_id="run-minimal-meta",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name=None,
            provider=None,
            model=None,
            total_examples=1,
            passed_examples=1,
            failed_examples=0,
            aggregate_metrics={},
        )
    )
    updated = load_overview_metrics(db_path=db_path)
    assert updated.total_eval_runs == 1
    assert updated.overall_pass_rate == pytest.approx(1.0)
    assert updated.mean_eval_latency_ms is None
    assert updated.eval_trend_rows[0]["f1_score"] is None
    assert updated.eval_trend_rows[0]["dataset"] == "unknown"


# ---------------------------------------------------------------------------
# Service-Layer Integration Tests
# ---------------------------------------------------------------------------


def test_evaluation_service_interactive_and_dataset_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "eval_svc.sqlite3"
    exp = create_tracked_experiment(
        name="dash-eval-exp",
        dataset_name="phase5_eval",
        provider="mock",
        model="mock-default",
        prompt_version="v1",
        scorers=available_scorers(),
        db_path=db_path,
    )

    # Single interactive evaluation with user-provided answer + required_facts & citation
    single = run_interactive_evaluation(
        question="What does HTTP 201 mean?",
        selected_scorers=["required_facts", "citation"],
        answer_mode="provided",
        provided_answer="HTTP 201 Created indicates a new resource was created (source: http_rest.md).",
        context="http_rest.md: 201 Created indicates a new resource was created.",
        expected_phrases=["201", "Created", "new resource"],
        persist=True,
        experiment_id=exp.experiment_id,
        db_path=db_path,
    )
    assert single.overall_passed is True
    assert single.persisted is True
    assert single.is_mock is True
    assert len(single.scorer_results) == 2

    # Generate response via local RAG in mock mode
    rag_eval = run_interactive_evaluation(
        question="What does HTTP 201 mean?",
        selected_scorers=["required_facts"],
        answer_mode="generate_rag",
        expected_phrases=["201"],
        provider_mode="mock",
        persist=False,
        db_path=db_path,
    )
    assert rag_eval.answer_source == "generated_rag"
    assert rag_eval.is_mock is True

    # Dataset evaluation mode persisted to SQLite
    summary, stored = run_dataset_evaluation(
        "data/datasets/phase5_eval.jsonl",
        provider_mode="mock",
        persist=True,
        experiment_id=exp.experiment_id,
        run_name="dash-ds-run",
        db_path=db_path,
    )
    assert stored is not None
    assert summary.total_cases == 17
    runs = list_tracked_runs(experiment_id=exp.experiment_id, db_path=db_path)
    assert len(runs) == 2


def test_judge_and_calibration_services(tmp_path: Path) -> None:
    db_path = tmp_path / "judge_svc.sqlite3"
    outcome, stored = evaluate_single_judge(
        question="What does HTTP 201 mean?",
        answer="HTTP 201 Created means a new resource was created.",
        context="",
        provider_mode="mock",
        persist=True,
        db_path=db_path,
    )
    assert isinstance(outcome, JudgeResult)
    assert outcome.groundedness_status == GroundednessStatus.NOT_APPLICABLE
    assert outcome.flags.is_mock is True
    assert stored is not None

    cal_report, cal_stored = run_judge_calibration_suite(
        "data/datasets/judge_calibration.jsonl",
        disagreement_threshold=2,
        provider_mode="mock",
        persist=True,
        db_path=db_path,
    )
    assert cal_report.total_examples == 10
    assert cal_stored is not None


def test_safety_history_comparison_and_report_downloads(tmp_path: Path) -> None:
    db_path = tmp_path / "full_svc.sqlite3"
    exp = create_tracked_experiment(name="compare-exp", db_path=db_path)

    s1, _ = run_dataset_evaluation(
        "data/datasets/phase5_eval.jsonl",
        persist=True,
        experiment_id=exp.experiment_id,
        run_name="base",
        db_path=db_path,
    )
    s2, _ = run_dataset_evaluation(
        "data/datasets/phase5_eval.jsonl",
        persist=True,
        experiment_id=exp.experiment_id,
        run_name="cand",
        db_path=db_path,
    )
    assert len(list_tracked_experiments(db_path=db_path)[0].run_ids) == 2

    run_obj, run_res = get_run_with_results(s1.run_id, db_path=db_path)
    assert run_obj.total_examples == 17
    assert len(run_res) == 17

    cmp = compare_runs_by_id(s1.run_id, s2.run_id, db_path=db_path)
    assert cmp.fair_comparison is True
    assert cmp.benchmark_comparison is not None

    # Safety run persisted & inspected
    safety_report, safety_stored = run_safety_evaluation(
        "data/datasets/safety_adversarial.jsonl",
        block_on_input_detection=True,
        provider_mode="mock",
        persist=True,
        experiment_id=exp.experiment_id,
        db_path=db_path,
    )
    assert safety_stored is not None
    assert safety_report.metrics.total_cases == 34
    assert len(list_tracked_safety_runs(db_path=db_path)) == 1
    srun, sres = get_safety_run_with_results(safety_report.run_id, db_path=db_path)
    assert len(sres) == 34
    assert srun.attack_success_rate == pytest.approx(0.0)

    # Reports exported (JSON, CSV, Markdown) & readable
    export_dir = tmp_path / "exported_reports"
    created_reports = export_reports_for_run(
        s1.run_id,
        output_dir=export_dir,
        formats=("json", "csv", "markdown"),
        db_path=db_path,
    )
    assert len(created_reports) == 3
    assert len(list_exportable_runs(db_path=db_path)) >= 3
    listed = list_stored_reports(run_id=s1.run_id, db_path=db_path)
    assert {r.format for r in listed} == {"json", "csv", "markdown"}
    for rep in listed:
        text, err = read_report_content(rep)
        assert err is None
        assert text and len(text) > 20


def test_service_error_handling_and_missing_report_file(tmp_path: Path) -> None:
    db_path = tmp_path / "errors.sqlite3"

    with pytest.raises(ValueError, match="Question"):
        run_interactive_evaluation(
            question="   ",
            selected_scorers=["required_facts"],
            db_path=db_path,
        )

    with pytest.raises(ValueError, match="JSON Schema"):
        run_interactive_evaluation(
            question="Return JSON",
            selected_scorers=["json_schema"],
            provided_answer='{"a": 1}',
            json_schema_text="",
            db_path=db_path,
        )

    # Deleted report file on disk is handled gracefully without crashing
    summary, _ = run_dataset_evaluation(
        "data/datasets/sample_eval.jsonl", persist=True, db_path=db_path
    )
    reps = export_reports_for_run(
        summary.run_id,
        output_dir=tmp_path / "rep_tmp",
        formats=("json",),
        db_path=db_path,
    )
    Path(reps[0].file_path or "").unlink()
    content, err = read_report_content(reps[0])
    assert content is None
    assert err is not None and "no longer exists" in err


def test_discover_datasets_finds_project_datasets() -> None:
    assert len(discover_dataset_files("eval")) >= 2
    assert any(p.name == "safety_adversarial.jsonl" for p in discover_dataset_files("safety"))
    assert any(p.name == "judge_calibration.jsonl" for p in discover_dataset_files("calibration"))


# ---------------------------------------------------------------------------
# Streamlit AppTest UI Startup, Navigation, Submission & No-Secret Tests
# ---------------------------------------------------------------------------


def test_streamlit_app_startup_empty_and_populated_navigation_and_no_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_secret = "sk-super-secret-do-not-expose-98765"
    monkeypatch.setenv("LLM_API_KEY", fake_secret)
    monkeypatch.setenv("PROVIDER_MODE", "mock")

    db_path = tmp_path / "apptest.sqlite3"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))

    # 1. Startup on an empty database across all 6 navigation pages
    at = AppTest.from_file(str(APP_MAIN_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert "Platform Overview" in [t.value for t in at.title]

    # Verify secret never rendered anywhere on startup
    all_rendered_text = " ".join(
        [m.value for m in at.markdown]
        + [i.value for i in at.info]
        + [c.value for c in at.caption]
    )
    assert fake_secret not in all_rendered_text

    for page_name in PAGE_NAMES[1:]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page '{page_name}': {at.exception}"

    # 2. Populate DB via service layer, then verify Overview + History + Reports render cleanly
    summary, _ = run_dataset_evaluation(
        "data/datasets/phase5_eval.jsonl", persist=True, db_path=db_path
    )
    run_safety_evaluation(
        "data/datasets/safety_adversarial.jsonl", persist=True, db_path=db_path
    )
    export_reports_for_run(
        summary.run_id,
        output_dir=tmp_path / "apptest_reports",
        formats=("json", "csv", "markdown"),
        db_path=db_path,
    )

    at_pop = AppTest.from_file(str(APP_MAIN_PATH), default_timeout=20)
    at_pop.run()
    assert not at_pop.exception
    # Check Overview KPI card displays real eval run count
    metric_values = {m.label: m.value for m in at_pop.metric}
    assert metric_values["Evaluation Runs"] == "1"
    assert metric_values["Safety Runs"] == "1"

    # Visit Reports & Experiments pages when populated
    for page_name in ("Run Evaluation", "LLM-as-a-Judge", "AI Safety Testing", "Experiments & History", "Reports"):
        at_pop.sidebar.radio[0].set_value(page_name).run()
        assert not at_pop.exception, f"Populated page '{page_name}' errored: {at_pop.exception}"
