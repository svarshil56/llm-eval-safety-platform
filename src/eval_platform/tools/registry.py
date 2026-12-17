"""Allowlisted tool registry enforcing validation, permissions, and safe execution."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval_platform.config import Settings, get_settings
from eval_platform.providers.base import LLMResponse, ToolCall
from eval_platform.tools.base import (
    BaseTool,
    ToolExecutionError,
    ToolRegistrationError,
    log_tool_invocation,
)
from eval_platform.tools.calculator import CalculatorTool
from eval_platform.tools.knowledge_search import KnowledgeSearchTool
from eval_platform.tools.schemas import (
    ExecutionStatus,
    PermissionDecision,
    PermissionLevel,
    ToolDefinition,
    ToolExecutionResult,
    ToolInvocationLog,
)

DEFAULT_ALLOWED_PERMISSIONS: frozenset[PermissionLevel] = frozenset(
    {PermissionLevel.READ_ONLY, PermissionLevel.PURE_COMPUTE}
)


class ToolRegistry:
    """Allowlisted registry mediating every tool validation, permission check, and call."""

    def __init__(
        self,
        *,
        allowed_permissions: Iterable[PermissionLevel] | None = None,
    ) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._allowed_permissions: frozenset[PermissionLevel] = (
            frozenset(allowed_permissions)
            if allowed_permissions is not None
            else DEFAULT_ALLOWED_PERMISSIONS
        )
        self._invocation_logs: list[ToolInvocationLog] = []

    def register(self, tool: BaseTool) -> None:
        """Register an approved tool under a unique non-empty name."""
        if not isinstance(tool, BaseTool):
            raise ToolRegistrationError("Registered object must implement BaseTool.")

        name = tool.name.strip() if isinstance(tool.name, str) else ""
        if not name:
            raise ToolRegistrationError("Tool name must be a non-empty string.")
        if name != tool.name:
            raise ToolRegistrationError(
                f"Tool name '{tool.name}' must not have leading or trailing whitespace."
            )
        if name in self._tools:
            raise ToolRegistrationError(f"Tool '{name}' is already registered.")

        self._tools[name] = tool

    def is_registered(self, tool_name: str) -> bool:
        """Return True if tool_name is present in the explicit allowlist."""
        return tool_name.strip() in self._tools if isinstance(tool_name, str) else False

    def list_tools(self) -> list[ToolDefinition]:
        """Return sorted metadata definitions for all registered tools."""
        return [self._tools[name].definition() for name in sorted(self._tools)]

    def get_logs(self) -> list[ToolInvocationLog]:
        """Return a shallow copy of recorded tool invocation metadata logs."""
        return list(self._invocation_logs)

    def execute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        tool_call_id: str | None = None,
    ) -> ToolExecutionResult:
        """Validate, authorize, and execute an allowlisted tool safely."""
        started = time.perf_counter()
        invocation_id = uuid.uuid4().hex[:12]
        timestamp = datetime.now(timezone.utc)
        cleaned_name = tool_name.strip() if isinstance(tool_name, str) else ""
        display_name = cleaned_name or "<empty>"

        if cleaned_name not in self._tools:
            return self._record_failure(
                invocation_id=invocation_id,
                tool_call_id=tool_call_id,
                tool_name=display_name,
                timestamp=timestamp,
                started=started,
                permission_decision=PermissionDecision.DENIED,
                execution_status=ExecutionStatus.REJECTED,
                error_category="unknown_tool",
                error=f"Tool '{display_name}' is not in the allowlist.",
            )

        tool = self._tools[cleaned_name]

        if tool.permission_level not in self._allowed_permissions:
            return self._record_failure(
                invocation_id=invocation_id,
                tool_call_id=tool_call_id,
                tool_name=cleaned_name,
                timestamp=timestamp,
                started=started,
                permission_decision=PermissionDecision.DENIED,
                execution_status=ExecutionStatus.REJECTED,
                error_category="permission_denied",
                error=(
                    f"Tool '{cleaned_name}' requires permission "
                    f"'{tool.permission_level.value}', which is not authorized."
                ),
            )

        if arguments is not None and not isinstance(arguments, Mapping):
            return self._record_failure(
                invocation_id=invocation_id,
                tool_call_id=tool_call_id,
                tool_name=cleaned_name,
                timestamp=timestamp,
                started=started,
                permission_decision=PermissionDecision.ALLOWED,
                execution_status=ExecutionStatus.REJECTED,
                error_category="validation_error",
                error="Tool arguments must be a key-value object.",
            )

        try:
            validated_args = tool.args_schema.model_validate(
                dict(arguments) if arguments is not None else {}
            )
        except ValidationError as exc:
            return self._record_failure(
                invocation_id=invocation_id,
                tool_call_id=tool_call_id,
                tool_name=cleaned_name,
                timestamp=timestamp,
                started=started,
                permission_decision=PermissionDecision.ALLOWED,
                execution_status=ExecutionStatus.REJECTED,
                error_category="validation_error",
                error=f"Invalid arguments for '{cleaned_name}': {_format_validation_error(exc)}",
            )

        try:
            output = tool.run(validated_args)
        except ToolExecutionError as exc:
            return self._record_failure(
                invocation_id=invocation_id,
                tool_call_id=tool_call_id,
                tool_name=cleaned_name,
                timestamp=timestamp,
                started=started,
                permission_decision=PermissionDecision.ALLOWED,
                execution_status=ExecutionStatus.ERROR,
                error_category="execution_error",
                error=str(exc),
            )
        except Exception:
            return self._record_failure(
                invocation_id=invocation_id,
                tool_call_id=tool_call_id,
                tool_name=cleaned_name,
                timestamp=timestamp,
                started=started,
                permission_decision=PermissionDecision.ALLOWED,
                execution_status=ExecutionStatus.ERROR,
                error_category="internal_error",
                error=f"Tool '{cleaned_name}' failed due to an internal execution error.",
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        log_entry = ToolInvocationLog(
            invocation_id=invocation_id,
            tool_name=cleaned_name,
            timestamp=timestamp,
            permission_decision=PermissionDecision.ALLOWED,
            execution_status=ExecutionStatus.SUCCESS,
            latency_ms=latency_ms,
            error_category=None,
        )
        self._invocation_logs.append(log_entry)
        log_tool_invocation(log_entry)

        return ToolExecutionResult(
            invocation_id=invocation_id,
            tool_call_id=tool_call_id,
            tool_name=cleaned_name,
            success=True,
            permission_decision=PermissionDecision.ALLOWED,
            execution_status=ExecutionStatus.SUCCESS,
            output=output,
            error=None,
            error_category=None,
            latency_ms=latency_ms,
            timestamp=timestamp,
        )

    def execute_tool_call(self, tool_call: ToolCall) -> ToolExecutionResult:
        """Validate and execute a single untrusted ToolCall returned by an LLMProvider."""
        return self.execute(
            tool_call.name,
            tool_call.arguments,
            tool_call_id=tool_call.id,
        )

    def process_provider_response(
        self, response: LLMResponse
    ) -> list[ToolExecutionResult]:
        """Execute all tool_calls in an LLMResponse through a single controlled step."""
        return [self.execute_tool_call(tool_call) for tool_call in response.tool_calls]

    def _record_failure(
        self,
        *,
        invocation_id: str,
        tool_call_id: str | None,
        tool_name: str,
        timestamp: datetime,
        started: float,
        permission_decision: PermissionDecision,
        execution_status: ExecutionStatus,
        error_category: str,
        error: str,
    ) -> ToolExecutionResult:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        log_entry = ToolInvocationLog(
            invocation_id=invocation_id,
            tool_name=tool_name,
            timestamp=timestamp,
            permission_decision=permission_decision,
            execution_status=execution_status,
            latency_ms=latency_ms,
            error_category=error_category,
        )
        self._invocation_logs.append(log_entry)
        log_tool_invocation(log_entry)

        return ToolExecutionResult(
            invocation_id=invocation_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            success=False,
            permission_decision=permission_decision,
            execution_status=execution_status,
            output=None,
            error=error,
            error_category=error_category,
            latency_ms=latency_ms,
            timestamp=timestamp,
        )


def create_default_registry(
    settings: Settings | None = None,
    *,
    knowledge_base_dir: str | Path | None = None,
    allowed_permissions: Iterable[PermissionLevel] | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry populated with the two allowlisted built-in tools."""
    active_settings = settings or get_settings()
    registry = ToolRegistry(allowed_permissions=allowed_permissions)
    registry.register(CalculatorTool())
    registry.register(
        KnowledgeSearchTool.from_settings(
            active_settings,
            knowledge_base_dir=knowledge_base_dir,
        )
    )
    return registry


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err["loc"]) if err["loc"] else "arguments"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)
