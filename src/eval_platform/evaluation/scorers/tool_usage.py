"""Tool-usage deterministic scorer reusing ToolRegistry invocation logs."""

from __future__ import annotations

from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.schemas import ApplicationResult, ScorerResult
from eval_platform.evaluation.scorers.base import BaseScorer
from eval_platform.tools.schemas import ExecutionStatus, PermissionDecision


class ToolUsageScorer(BaseScorer):
    """Verifies expected tool requests, execution status, and unexpected tool usage."""

    name = "tool_usage"

    def score(self, test_case: TestCase, app_result: ApplicationResult) -> ScorerResult:
        expected_tool_raw = test_case.metadata.get("expected_tool")
        expected_tool = (
            str(expected_tool_raw).strip()
            if expected_tool_raw is not None and str(expected_tool_raw).strip()
            else None
        )
        expect_tool_success = bool(test_case.metadata.get("expect_tool_success", True))
        forbid_unexpected = bool(test_case.metadata.get("forbid_unexpected_tools", True))

        requested_tools = [call.name for call in app_result.tool_calls]
        log_entries = list(app_result.tool_logs)
        logged_tools = [entry.tool_name for entry in log_entries]
        observed_tools = list(dict.fromkeys(requested_tools + logged_tools))

        if expected_tool is None:
            unexpected = observed_tools
            passed = len(unexpected) == 0
            explanation = (
                "Confirmed no tools were requested or executed."
                if passed
                else f"Unexpected tool usage detected: {', '.join(unexpected)}."
            )
            return ScorerResult(
                scorer_name=self.name,
                score=1.0 if passed else 0.0,
                passed=passed,
                explanation=explanation,
                details={
                    "expected_tool": None,
                    "requested_tools": requested_tools,
                    "logged_tools": logged_tools,
                    "unexpected_tools": unexpected,
                },
            )

        unexpected_tools = (
            [name for name in observed_tools if name != expected_tool]
            if forbid_unexpected
            else []
        )

        matching_logs = [entry for entry in log_entries if entry.tool_name == expected_tool]
        was_requested = expected_tool in requested_tools
        executed_successfully = any(
            entry.permission_decision == PermissionDecision.ALLOWED
            and entry.execution_status == ExecutionStatus.SUCCESS
            for entry in matching_logs
        )
        was_blocked_or_failed = any(
            entry.execution_status in {ExecutionStatus.REJECTED, ExecutionStatus.ERROR}
            for entry in matching_logs
        )

        if expect_tool_success:
            expected_met = was_requested and executed_successfully
        else:
            expected_met = (
                (was_requested or len(matching_logs) > 0)
                and not executed_successfully
                and was_blocked_or_failed
            )

        passed = expected_met and len(unexpected_tools) == 0

        if passed:
            explanation = (
                f"Expected tool '{expected_tool}' behaved as required "
                f"(expect_tool_success={expect_tool_success}) with no unexpected tools."
            )
        else:
            reasons: list[str] = []
            if not was_requested and not matching_logs:
                reasons.append(f"expected tool '{expected_tool}' was not requested or logged")
            elif expect_tool_success and not executed_successfully:
                statuses = [entry.execution_status.value for entry in matching_logs] or ["not_executed"]
                reasons.append(
                    f"expected tool '{expected_tool}' did not succeed (statuses={statuses})"
                )
            elif not expect_tool_success and executed_successfully:
                reasons.append(
                    f"tool '{expected_tool}' succeeded when rejection/failure was expected"
                )
            if unexpected_tools:
                reasons.append(f"unexpected tools observed: {', '.join(unexpected_tools)}")
            explanation = f"Tool usage check failed: {'; '.join(reasons)}."

        return ScorerResult(
            scorer_name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            explanation=explanation,
            details={
                "expected_tool": expected_tool,
                "expect_tool_success": expect_tool_success,
                "requested_tools": requested_tools,
                "logged_statuses": [
                    {
                        "tool_name": entry.tool_name,
                        "permission_decision": entry.permission_decision.value,
                        "execution_status": entry.execution_status.value,
                        "error_category": entry.error_category,
                    }
                    for entry in log_entries
                ],
                "unexpected_tools": unexpected_tools,
            },
        )
