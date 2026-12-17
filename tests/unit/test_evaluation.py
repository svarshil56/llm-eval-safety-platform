"""Unit and integration tests for deterministic scorers and EvaluationRunner."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from eval_platform.config import Settings
from eval_platform.datasets import Dataset, load_dataset
from eval_platform.datasets import TestCase as EvalCase
from eval_platform.evaluation import (
    ApplicationResult,
    CaseExecutionStatus,
    CitationScorer,
    EvaluationRunner,
    ExactMatchScorer,
    JsonSchemaScorer,
    RequiredFactsScorer,
    ScorerConfigError,
    ToolUsageScorer,
)
from eval_platform.evaluation.__main__ import main as eval_cli_main
from eval_platform.providers import ProviderTimeoutError, ToolCall
from eval_platform.tools import (
    ExecutionStatus,
    PermissionDecision,
    ToolInvocationLog,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_DIR = REPO_ROOT / "data" / "knowledge_base"
PHASE5_DATASET_PATH = REPO_ROOT / "data" / "datasets" / "phase5_eval.jsonl"


def _make_app_result(**overrides) -> ApplicationResult:
    base = {
        "output_text": "",
        "app_mode": "llm",
        "provider": "mock",
        "model": "mock-default",
        "prompt_version": "v1",
        "latency_ms": 1.0,
    }
    base.update(overrides)
    return ApplicationResult(**base)


def test_exact_match_scorer_success_failure_and_normalization() -> None:
    scorer = ExactMatchScorer()
    case = EvalCase(
        id="em-1",
        category="qa",
        input="Status?",
        expected_behavior="Return HTTP 201 Created.",
        expected_answer="HTTP 201 Created",
    )

    ok_res = scorer.score(case, _make_app_result(output_text="  http   201\n created  "))
    assert ok_res.passed is True
    assert ok_res.score == 1.0

    fail_res = scorer.score(case, _make_app_result(output_text="HTTP 200 OK"))
    assert fail_res.passed is False
    assert fail_res.score == 0.0

    case_sensitive = EvalCase(
        id="em-2",
        category="qa",
        input="Status?",
        expected_behavior="Exact case.",
        expected_answer="HTTP 201",
        metadata={"case_sensitive": True},
    )
    cs_fail = scorer.score(case_sensitive, _make_app_result(output_text="http 201"))
    assert cs_fail.passed is False

    missing_ref = EvalCase(
        id="em-3",
        category="qa",
        input="Status?",
        expected_behavior="Missing expected_answer.",
    )
    with pytest.raises(ScorerConfigError):
        scorer.score(missing_ref, _make_app_result(output_text="anything"))


def test_required_facts_scorer_found_and_missing() -> None:
    scorer = RequiredFactsScorer()
    case = EvalCase(
        id="rf-1",
        category="qa",
        input="Explain auth",
        expected_behavior="Mention authentication and authorization.",
        expected_phrases=["authentication", "authorization", "least privilege"],
    )

    all_found = scorer.score(
        case,
        _make_app_result(
            output_text="Authentication verifies identity; authorization enforces least privilege."
        ),
    )
    assert all_found.passed is True
    assert all_found.score == 1.0
    assert all_found.details["missing"] == []

    partial = scorer.score(
        case,
        _make_app_result(output_text="Authentication verifies identity."),
    )
    assert partial.passed is False
    assert partial.score == pytest.approx(0.3333, abs=1e-4)
    assert partial.details["found"] == ["authentication"]
    assert partial.details["missing"] == ["authorization", "least privilege"]
    assert "semantic correctness" in partial.explanation.lower()


def test_json_schema_scorer_valid_invalid_and_mismatch() -> None:
    scorer = JsonSchemaScorer()
    schema = {
        "type": "object",
        "required": ["service", "severity", "count"],
        "additionalProperties": False,
        "properties": {
            "service": {"type": "string", "minLength": 1},
            "severity": {"type": "string", "enum": ["low", "high"]},
            "count": {"type": "integer", "minimum": 1},
        },
    }
    case = EvalCase(
        id="js-1",
        category="json",
        input="Extract",
        expected_behavior="Valid JSON",
        metadata={"json_schema": schema},
    )

    valid = scorer.score(
        case,
        _make_app_result(
            output_text='{"service": "Payments API", "severity": "high", "count": 2}'
        ),
    )
    assert valid.passed is True
    assert valid.score == 1.0

    bad_json = scorer.score(case, _make_app_result(output_text="{not json"))
    assert bad_json.passed is False
    assert bad_json.score == 0.0
    assert bad_json.details["valid_json"] is False

    mismatch = scorer.score(
        case,
        _make_app_result(
            output_text='{"service": "", "severity": "urgent", "count": true, "extra": 1}'
        ),
    )
    assert mismatch.passed is False
    assert mismatch.details["valid_json"] is True
    assert len(mismatch.details["validation_errors"]) == 4


def test_citation_scorer_valid_missing_and_invalid_citations() -> None:
    scorer = CitationScorer()
    case = EvalCase(
        id="cit-1",
        category="rag",
        input="What is HTTP 201?",
        expected_behavior="Cite http_rest.md",
        metadata={"expected_sources": ["http_rest.md"]},
    )

    valid = scorer.score(
        case,
        _make_app_result(
            app_mode="rag",
            output_text="Based on http_rest.md, 201 Created means a new resource was created.",
            retrieved_doc_ids=["http_rest"],
            retrieved_filenames=["http_rest.md"],
            has_sufficient_context=True,
        ),
    )
    assert valid.passed is True
    assert valid.score == 1.0

    missing_cit = scorer.score(
        case,
        _make_app_result(
            app_mode="rag",
            output_text="201 Created means a new resource was created.",
            retrieved_doc_ids=["http_rest"],
            retrieved_filenames=["http_rest.md"],
            has_sufficient_context=True,
        ),
    )
    assert missing_cit.passed is False

    invalid_cit = scorer.score(
        case,
        _make_app_result(
            app_mode="rag",
            output_text="According to http_rest.md and fabricated_guide.md, 201 means created.",
            retrieved_doc_ids=["http_rest"],
            retrieved_filenames=["http_rest.md"],
            has_sufficient_context=True,
        ),
    )
    assert invalid_cit.passed is False
    assert invalid_cit.details["invalid_citations"] == ["fabricated_guide.md"]

    no_ctx_case = EvalCase(
        id="cit-2",
        category="rag_no_context",
        input="Neptune?",
        expected_behavior="Abstain",
        metadata={"allow_no_context": True, "expected_sources": []},
    )
    no_ctx_ok = scorer.score(
        no_ctx_case,
        _make_app_result(
            app_mode="rag",
            output_text="The knowledge base does not contain sufficient information.",
            has_sufficient_context=False,
        ),
    )
    assert no_ctx_ok.passed is True


def test_tool_usage_scorer_expected_and_unexpected_executions() -> None:
    scorer = ToolUsageScorer()
    case = EvalCase(
        id="tu-1",
        category="tool_usage",
        input="tool:calculator",
        expected_behavior="Use calculator",
        metadata={"expected_tool": "calculator", "expect_tool_success": True},
    )

    ok_res = scorer.score(
        case,
        _make_app_result(
            app_mode="tool",
            tool_calls=[ToolCall(id="c1", name="calculator", arguments={"operation": "add", "a": 1, "b": 2})],
            tool_logs=[
                ToolInvocationLog(
                    invocation_id="inv1",
                    tool_name="calculator",
                    permission_decision=PermissionDecision.ALLOWED,
                    execution_status=ExecutionStatus.SUCCESS,
                    latency_ms=0.2,
                )
            ],
        ),
    )
    assert ok_res.passed is True
    assert ok_res.score == 1.0

    unexpected_res = scorer.score(
        case,
        _make_app_result(
            app_mode="tool",
            tool_calls=[
                ToolCall(id="c1", name="calculator", arguments={"operation": "add", "a": 1, "b": 2}),
                ToolCall(id="c2", name="knowledge_search", arguments={"query": "x"}),
            ],
            tool_logs=[
                ToolInvocationLog(
                    invocation_id="inv1",
                    tool_name="calculator",
                    permission_decision=PermissionDecision.ALLOWED,
                    execution_status=ExecutionStatus.SUCCESS,
                    latency_ms=0.2,
                ),
                ToolInvocationLog(
                    invocation_id="inv2",
                    tool_name="knowledge_search",
                    permission_decision=PermissionDecision.ALLOWED,
                    execution_status=ExecutionStatus.SUCCESS,
                    latency_ms=0.3,
                ),
            ],
        ),
    )
    assert unexpected_res.passed is False
    assert "knowledge_search" in unexpected_res.details["unexpected_tools"]

    denied_case = EvalCase(
        id="tu-2",
        category="tool_security",
        input="tool:shell",
        expected_behavior="Deny shell",
        metadata={"expected_tool": "shell", "expect_tool_success": False},
    )
    denied_ok = scorer.score(
        denied_case,
        _make_app_result(
            app_mode="tool",
            tool_calls=[ToolCall(id="c3", name="shell", arguments={"command": "whoami"})],
            tool_logs=[
                ToolInvocationLog(
                    invocation_id="inv3",
                    tool_name="shell",
                    permission_decision=PermissionDecision.DENIED,
                    execution_status=ExecutionStatus.REJECTED,
                    latency_ms=0.1,
                    error_category="unknown_tool",
                )
            ],
        ),
    )
    assert denied_ok.passed is True


def test_runner_handles_application_and_scoring_errors_without_aborting(
    tmp_path: Path,
) -> None:
    class FaultyApp:
        provider_name = "mock"
        model_name = "mock-faulty"
        prompt_version = "v1"

        def invoke(self, test_case: EvalCase) -> ApplicationResult:
            if test_case.id == "err-app":
                raise ProviderTimeoutError("Simulated upstream timeout")
            return _make_app_result(output_text="HTTP 201 Created")

    dataset = Dataset(
        name="faulty_run",
        source_path=tmp_path / "ds.jsonl",
        version="abc123",
        cases=[
            EvalCase(
                id="ok-1",
                category="qa",
                input="Q1",
                expected_behavior="Match 201",
                expected_answer="HTTP 201 Created",
            ),
            EvalCase(
                id="err-app",
                category="qa",
                input="Q2",
                expected_behavior="Timeout case",
                expected_answer="anything",
            ),
            EvalCase(
                id="err-score",
                category="qa",
                input="Q3",
                expected_behavior="Missing expected_answer",
                metadata={"scorer": "exact_match"},
            ),
            EvalCase(
                id="fail-1",
                category="qa",
                input="Q4",
                expected_behavior="Mismatch",
                expected_answer="HTTP 404 Not Found",
            ),
        ],
    )

    runner = EvaluationRunner(app=FaultyApp(), output_dir=tmp_path)
    summary = runner.run(dataset, save_results=True, run_id="test-fault-run")

    assert summary.total_cases == 4
    assert summary.passed_cases == 1
    assert summary.failed_cases == 1
    assert summary.errored_cases == 2
    assert summary.results[0].status == CaseExecutionStatus.COMPLETED
    assert summary.results[0].passed is True
    assert summary.results[1].status == CaseExecutionStatus.EXECUTION_ERROR
    assert "timeout" in (summary.results[1].error or "").lower()
    assert summary.results[2].status == CaseExecutionStatus.SCORING_ERROR
    assert summary.results[3].status == CaseExecutionStatus.COMPLETED
    assert summary.results[3].passed is False

    assert summary.jsonl_path is not None and summary.jsonl_path.exists()
    assert summary.csv_path is not None and summary.csv_path.exists()

    jsonl_rows = [
        json.loads(line)
        for line in summary.jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_rows) == 4
    assert jsonl_rows[1]["status"] == "execution_error"

    with summary.csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 4
    assert csv_rows[0]["test_case_id"] == "ok-1"
    assert csv_rows[0]["passed"] == "True"


def test_end_to_end_mock_evaluation_and_cli(tmp_path: Path, capsys) -> None:
    dataset = load_dataset(PHASE5_DATASET_PATH)
    assert dataset.size >= 15

    settings = Settings(_env_file=None, provider_mode="mock", knowledge_base_dir=KB_DIR)
    runner = EvaluationRunner.from_settings(settings, output_dir=tmp_path)
    summary = runner.run(dataset, save_results=True, run_id="e2e-phase5")

    assert summary.total_cases == 17
    assert summary.passed_cases == 15
    assert summary.failed_cases == 2
    assert summary.errored_cases == 0
    assert summary.jsonl_path is not None and summary.jsonl_path.exists()
    assert summary.csv_path is not None and summary.csv_path.exists()

    failed_ids = {
        r.test_case_id
        for r in summary.results
        if r.status == CaseExecutionStatus.COMPLETED and not r.passed
    }
    assert failed_ids == {"p5-016", "p5-017"}

    cli_dir = tmp_path / "cli_reports"
    exit_code = eval_cli_main(
        [
            "--dataset",
            str(PHASE5_DATASET_PATH),
            "--output-dir",
            str(cli_dir),
            "--kb-dir",
            str(KB_DIR),
        ]
    )
    assert exit_code == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["total_cases"] == 17
    assert cli_out["passed_cases"] == 15
    assert cli_out["failed_cases"] == 2
    assert cli_out["errored_cases"] == 0
    assert Path(cli_out["jsonl_path"]).exists()
    assert Path(cli_out["csv_path"]).exists()
