"""Base tool contract, tool exceptions, and safe metadata-only logging."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from eval_platform.tools.schemas import (
    PermissionLevel,
    ToolDefinition,
    ToolInvocationLog,
)

logger = logging.getLogger("eval_platform.tools")


class ToolError(RuntimeError):
    """Base exception for tool registration, validation, permission, and execution errors."""


class ToolRegistrationError(ToolError):
    """Raised when registering an invalid or duplicate tool."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail schema validation."""


class ToolPermissionError(ToolError):
    """Raised when a requested tool is unknown or unauthorized."""


class ToolExecutionError(ToolError):
    """Raised when an authorized tool fails safely during execution."""


class BaseTool(ABC):
    """Abstract base class implemented by every allowlisted tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    permission_level: PermissionLevel

    @abstractmethod
    def run(self, args: BaseModel) -> dict[str, Any]:
        """Execute the tool with pre-validated Pydantic arguments."""

    def definition(self) -> ToolDefinition:
        """Return serializable metadata and JSON Schema for this tool."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            permission_level=self.permission_level,
            args_schema=self.args_schema.model_json_schema(),
        )


def log_tool_invocation(entry: ToolInvocationLog) -> None:
    """Emit structured metadata-only logs without secrets or sensitive payloads."""
    logger.info(
        "invocation_id=%s tool_name=%s timestamp=%s permission_decision=%s "
        "execution_status=%s latency_ms=%.3f error_category=%s",
        entry.invocation_id,
        entry.tool_name,
        entry.timestamp.isoformat(),
        entry.permission_decision.value,
        entry.execution_status.value,
        entry.latency_ms,
        entry.error_category or "none",
    )
