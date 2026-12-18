"""Unit tests for Phase 2 CI regression gate CLI and Markdown output."""

from __future__ import annotations

import json
from pathlib import Path

from eval_platform.ci_gate import format_regression_markdown, main as ci_gate_main
from eval_platform.config import Settings
from eval_platform.storage import (
    RunType,
    StorageService,
    StoredEvaluationResult,
    StoredRun,
)


def test_ci_gate_standalone_mock_pass_and_outputs(tmp_path: Path) -> None:
    json_out = tmp_path / "gate.json"
    md_out = tmp_path / "gate.md"
    exit_code = ci_gate_main(
        [
            "--dataset",
            "data/datasets/sample_eval.jsonl",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert exit_code == 0
    assert json_out.exists()
    assert md_out.exists()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["decision"] == "PASS"
    md_text = md_out.read_text(encoding="utf-8")
    assert "Regression Gate: **PASS**" in md_text


def test_ci_gate_exits_nonzero_on_regression_fail_and_optional_review(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "ci.sqlite3"
    storage = StorageService.from_settings(Settings(_env_file=None), db_path=db_path)

    storage.runs.create_run(
        StoredRun(
            run_id="ci-base",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            provider="mock",
            model="m1",
            total_examples=2,
            passed_examples=2,
            failed_examples=0,
        ),
        [
            StoredEvaluationResult(
                result_id="ci-base::1",
                run_id="ci-base",
                test_case_id="tc-1",
                expected_outcome="PASS",
                actual_outcome="PASS",
                passed=True,
                score=1.0,
                latency_ms=10.0,
            ),
            StoredEvaluationResult(
                result_id="ci-base::2",
                run_id="ci-base",
                test_case_id="tc-2",
                expected_outcome="PASS",
                actual_outcome="PASS",
                passed=True,
                score=1.0,
                latency_ms=10.0,
            ),
        ],
    )

    # Candidate with 1 newly failing case -> FAIL -> exit code 2
    storage.runs.create_run(
        StoredRun(
            run_id="ci-fail",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="ds.jsonl",
            provider="mock",
            model="m2",
            total_examples=2,
            passed_examples=1,
            failed_examples=1,
        ),
        [
            StoredEvaluationResult(
                result_id="ci-fail::1",
                run_id="ci-fail",
                test_case_id="tc-1",
                expected_outcome="PASS",
                actual_outcome="PASS",
                passed=True,
                score=1.0,
                latency_ms=10.0,
            ),
            StoredEvaluationResult(
                result_id="ci-fail::2",
                run_id="ci-fail",
                test_case_id="tc-2",
                expected_outcome="PASS",
                actual_outcome="FAIL",
                passed=False,
                score=0.0,
                latency_ms=10.0,
            ),
        ],
    )
    md_out = tmp_path / "fail.md"
    fail_code = ci_gate_main(
        [
            "--db-path",
            str(db_path),
            "--baseline-run",
            "ci-base",
            "--candidate-run",
            "ci-fail",
            "--markdown-out",
            str(md_out),
        ]
    )
    assert fail_code == 2
    assert "Regression Gate: **FAIL**" in md_out.read_text(encoding="utf-8")
    assert "tc-2" in md_out.read_text(encoding="utf-8")

    # Candidate with dataset mismatch -> REVIEW -> 0 by default, 1 with --fail-on-review
    storage.runs.create_run(
        StoredRun(
            run_id="ci-review",
            run_type=RunType.DETERMINISTIC_EVAL,
            dataset_name="other.jsonl",
            provider="mock",
            model="m2",
            total_examples=1,
            passed_examples=1,
            failed_examples=0,
        ),
        [
            StoredEvaluationResult(
                result_id="ci-review::1",
                run_id="ci-review",
                test_case_id="tc-99",
                expected_outcome="PASS",
                actual_outcome="PASS",
                passed=True,
                score=1.0,
                latency_ms=10.0,
            ),
        ],
    )
    assert (
        ci_gate_main(
            [
                "--db-path",
                str(db_path),
                "--baseline-run",
                "ci-base",
                "--candidate-run",
                "ci-review",
            ]
        )
        == 0
    )
    assert (
        ci_gate_main(
            [
                "--db-path",
                str(db_path),
                "--baseline-run",
                "ci-base",
                "--candidate-run",
                "ci-review",
                "--fail-on-review",
            ]
        )
        == 1
    )
    # Smoke format helper
    assert callable(format_regression_markdown)
