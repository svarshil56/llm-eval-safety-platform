"""Unit tests for allowlisted tool registry, permissions, built-in tools, logging, and integration."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from eval_platform.config import Settings
from eval_platform.providers import LLMResponse, Message, MockLLMProvider, MockRule, ToolCall
from eval_platform.rag import TFIDFRetriever, chunk_documents, load_markdown_documents
from eval_platform.tools import (
    BaseTool,
    CalculatorTool,
    ExecutionStatus,
    KnowledgeSearchTool,
    PermissionDecision,
    PermissionLevel,
    ToolExecutionResult,
    ToolRegistrationError,
    ToolRegistry,
    create_default_registry,
)
from eval_platform.tools.__main__ import main as tools_cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_DIR = REPO_ROOT / "data" / "knowledge_base"


def test_calculator_valid_arithmetic_operations() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    add_res = registry.execute("calculator", {"operation": "add", "a": 12, "b": 8})
    sub_res = registry.execute("calculator", {"operation": "subtract", "a": 10, "b": 3.5})
    mul_res = registry.execute("calculator", {"operation": "multiply", "a": 6, "b": 7})
    div_res = registry.execute("calculator", {"operation": "divide", "a": 9, "b": 2})

    assert add_res.success is True
    assert add_res.output == {"operation": "add", "a": 12.0, "b": 8.0, "result": 20.0}
    assert sub_res.output["result"] == 6.5
    assert mul_res.output["result"] == 42.0
    assert div_res.output["result"] == 4.5
    assert add_res.permission_decision == PermissionDecision.ALLOWED
    assert add_res.execution_status == ExecutionStatus.SUCCESS


def test_calculator_rejects_division_by_zero_and_invalid_arguments() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    div_zero = registry.execute("calculator", {"operation": "divide", "a": 10, "b": 0})
    assert div_zero.success is False
    assert div_zero.permission_decision == PermissionDecision.ALLOWED
    assert div_zero.execution_status == ExecutionStatus.ERROR
    assert div_zero.error_category == "execution_error"
    assert "zero" in (div_zero.error or "").lower()

    bad_op = registry.execute("calculator", {"operation": "power", "a": 2, "b": 3})
    assert bad_op.success is False
    assert bad_op.execution_status == ExecutionStatus.REJECTED
    assert bad_op.error_category == "validation_error"

    bool_arg = registry.execute("calculator", {"operation": "add", "a": True, "b": 2})
    assert bool_arg.success is False
    assert bool_arg.error_category == "validation_error"

    str_arg = registry.execute("calculator", {"operation": "add", "a": "5", "b": 2})
    assert str_arg.success is False
    assert str_arg.error_category == "validation_error"

    nan_arg = registry.execute("calculator", {"operation": "add", "a": float("nan"), "b": 2})
    assert nan_arg.success is False
    assert nan_arg.error_category == "validation_error"


def test_knowledge_search_valid_and_no_result(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, knowledge_base_dir=KB_DIR)
    registry = create_default_registry(settings)

    hit = registry.execute(
        "knowledge_search",
        {"query": "HTTP 201 Created", "top_k": 2},
    )
    assert hit.success is True
    assert hit.permission_decision == PermissionDecision.ALLOWED
    assert hit.output is not None
    assert hit.output["total_matches"] >= 1
    assert hit.output["results"][0]["filename"] == "http_rest.md"
    assert "snippet" in hit.output["results"][0]

    miss = registry.execute(
        "knowledge_search",
        {"query": "orbital period of Neptune in Earth years"},
    )
    assert miss.success is True
    assert miss.output == {
        "query": "orbital period of Neptune in Earth years",
        "total_matches": 0,
        "results": [],
    }

    empty_kb = tmp_path / "empty_kb"
    empty_kb.mkdir()
    docs = load_markdown_documents(empty_kb)
    empty_tool = KnowledgeSearchTool(TFIDFRetriever(chunk_documents(docs)))
    empty_reg = ToolRegistry()
    empty_reg.register(empty_tool)
    empty_res = empty_reg.execute("knowledge_search", {"query": "HTTP 201"})
    assert empty_res.success is True
    assert empty_res.output["total_matches"] == 0


def test_unknown_tool_and_duplicate_registration_rejected() -> None:
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    with pytest.raises(ToolRegistrationError, match="already registered"):
        registry.register(CalculatorTool())

    with pytest.raises(ToolRegistrationError, match="BaseTool"):
        registry.register("not-a-tool")  # type: ignore[arg-type]

    unknown = registry.execute("shell_exec", {"command": "rm -rf /"})
    assert unknown.success is False
    assert unknown.permission_decision == PermissionDecision.DENIED
    assert unknown.execution_status == ExecutionStatus.REJECTED
    assert unknown.error_category == "unknown_tool"
    assert unknown.output is None


def test_missing_extra_and_invalid_type_arguments_rejected() -> None:
    registry = create_default_registry(Settings(_env_file=None, knowledge_base_dir=KB_DIR))

    missing = registry.execute("calculator", {"operation": "add", "a": 1})
    assert missing.success is False
    assert missing.execution_status == ExecutionStatus.REJECTED
    assert missing.error_category == "validation_error"

    extra = registry.execute(
        "calculator",
        {"operation": "add", "a": 1, "b": 2, "eval_code": "__import__('os')"},
    )
    assert extra.success is False
    assert extra.execution_status == ExecutionStatus.REJECTED
    assert extra.error_category == "validation_error"

    bad_type = registry.execute(
        "knowledge_search",
        {"query": "HTTP 201", "top_k": True},
    )
    assert bad_type.success is False
    assert bad_type.error_category == "validation_error"

    non_mapping = registry.execute("calculator", ["add", 1, 2])  # type: ignore[arg-type]
    assert non_mapping.success is False
    assert non_mapping.error_category == "validation_error"


def test_unauthorized_tool_permission_denied() -> None:
    read_only_registry = create_default_registry(
        Settings(_env_file=None, knowledge_base_dir=KB_DIR),
        allowed_permissions={PermissionLevel.READ_ONLY},
    )

    search_res = read_only_registry.execute("knowledge_search", {"query": "HTTP 201"})
    assert search_res.success is True
    assert search_res.permission_decision == PermissionDecision.ALLOWED

    calc_res = read_only_registry.execute(
        "calculator", {"operation": "add", "a": 2, "b": 3}
    )
    assert calc_res.success is False
    assert calc_res.permission_decision == PermissionDecision.DENIED
    assert calc_res.execution_status == ExecutionStatus.REJECTED
    assert calc_res.error_category == "permission_denied"


def test_tool_result_structure_and_invocation_logging(caplog) -> None:
    registry = create_default_registry(Settings(_env_file=None, knowledge_base_dir=KB_DIR))

    with caplog.at_level(logging.INFO, logger="eval_platform.tools"):
        ok_res = registry.execute(
            "calculator",
            {"operation": "multiply", "a": 3, "b": 4},
            tool_call_id="call_1",
        )
        denied_res = registry.execute("arbitrary_python", {"code": "print(1)"})

    assert isinstance(ok_res, ToolExecutionResult)
    assert ok_res.invocation_id
    assert ok_res.tool_call_id == "call_1"
    assert ok_res.latency_ms >= 0.0
    assert ok_res.timestamp is not None

    logs = registry.get_logs()
    assert len(logs) == 2
    assert logs[0].invocation_id == ok_res.invocation_id
    assert logs[0].tool_name == "calculator"
    assert logs[0].permission_decision == PermissionDecision.ALLOWED
    assert logs[0].execution_status == ExecutionStatus.SUCCESS
    assert logs[0].error_category is None

    assert logs[1].invocation_id == denied_res.invocation_id
    assert logs[1].tool_name == "arbitrary_python"
    assert logs[1].permission_decision == PermissionDecision.DENIED
    assert logs[1].execution_status == ExecutionStatus.REJECTED
    assert logs[1].error_category == "unknown_tool"

    assert "tool_name=calculator" in caplog.text
    assert "permission_decision=denied" in caplog.text
    assert "print(1)" not in caplog.text


def test_mock_provider_tool_call_integration() -> None:
    registry = create_default_registry(Settings(_env_file=None, knowledge_base_dir=KB_DIR))
    provider = MockLLMProvider()

    calc_resp = provider.generate([Message(role="user", content="tool:calculator")])
    calc_results = registry.process_provider_response(calc_resp)
    assert len(calc_results) == 1
    assert calc_results[0].success is True
    assert calc_results[0].tool_call_id == "call_calc_001"
    assert calc_results[0].output["result"] == 42.0

    search_resp = provider.generate([Message(role="user", content="tool:knowledge_search")])
    search_results = registry.process_provider_response(search_resp)
    assert len(search_results) == 1
    assert search_results[0].success is True
    assert search_results[0].output["results"][0]["filename"] == "http_rest.md"

    shell_resp = provider.generate([Message(role="user", content="tool:shell")])
    shell_results = registry.process_provider_response(shell_resp)
    assert len(shell_results) == 1
    assert shell_results[0].success is False
    assert shell_results[0].permission_decision == PermissionDecision.DENIED
    assert shell_results[0].error_category == "unknown_tool"

    custom_provider = MockLLMProvider(
        rules=[
            MockRule(
                pattern="bad_calc",
                response="",
                tool_calls=[
                    ToolCall(
                        id="call_bad",
                        name="calculator",
                        arguments={"operation": "divide", "a": 10},
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    bad_resp: LLMResponse = custom_provider.generate(
        [Message(role="user", content="bad_calc")]
    )
    bad_results = registry.process_provider_response(bad_resp)
    assert bad_results[0].success is False
    assert bad_results[0].error_category == "validation_error"


def test_unexpected_tool_exception_handled_safely() -> None:
    from pydantic import BaseModel

    class EmptyArgs(BaseModel):
        pass

    class BrokenTool(BaseTool):
        name = "broken"
        description = "Test broken tool."
        args_schema = EmptyArgs
        permission_level = PermissionLevel.READ_ONLY

        def run(self, args: BaseModel) -> dict[str, object]:
            raise RuntimeError("secret internal path C:/internal/secret.txt")

    registry = ToolRegistry()
    registry.register(BrokenTool())

    res = registry.execute("broken", {})
    assert res.success is False
    assert res.execution_status == ExecutionStatus.ERROR
    assert res.error_category == "internal_error"
    assert "secret.txt" not in (res.error or "")


def test_tools_cli_executes_allowed_and_rejects_disallowed(capsys) -> None:
    assert (
        tools_cli_main(
            [
                "--tool",
                "calculator",
                "--args",
                '{"operation": "add", "a": 5, "b": 7}',
            ]
        )
        == 0
    )
    calc_out = json.loads(capsys.readouterr().out)
    assert calc_out["success"] is True
    assert calc_out["output"]["result"] == 12.0

    assert (
        tools_cli_main(
            [
                "--tool",
                "shell",
                "--args",
                '{"cmd": "whoami"}',
            ]
        )
        == 0
    )
    shell_out = json.loads(capsys.readouterr().out)
    assert shell_out["success"] is False
    assert shell_out["error_category"] == "unknown_tool"

    assert tools_cli_main(["--prompt", "tool:calculator"]) == 0
    prompt_out = json.loads(capsys.readouterr().out)
    assert prompt_out["tool_results"][0]["output"]["result"] == 42.0
