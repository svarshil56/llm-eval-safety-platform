"""Pydantic schemas for tool permissions, execution results, and invocation logs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PermissionLevel(str, Enum):
    """Least-privilege capability categories assigned to registered tools."""

    READ_ONLY = "read_only"
    PURE_COMPUTE = "pure_compute"


class PermissionDecision(str, Enum):
    """Outcome of checking tool allowlist and permission authorization."""

    ALLOWED = "allowed"
    DENIED = "denied"


class ExecutionStatus(str, Enum):
    """Outcome of a single tool invocation request."""

    SUCCESS = "success"
    REJECTED = "rejected"
    ERROR = "error"


class ToolDefinition(BaseModel):
    """Public metadata describing an allowlisted tool and its argument schema."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    permission_level: PermissionLevel
    args_schema: dict[str, Any]


class ToolInvocationLog(BaseModel):
    """Metadata-only audit record emitted for every tool invocation attempt."""

    model_config = ConfigDict(extra="forbid")

    invocation_id: str
    tool_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    permission_decision: PermissionDecision
    execution_status: ExecutionStatus
    latency_ms: float = Field(ge=0.0)
    error_category: str | None = None


class ToolExecutionResult(BaseModel):
    """Structured result returned by the ToolRegistry for every tool request."""

    model_config = ConfigDict(extra="forbid")

    invocation_id: str
    tool_call_id: str | None = None
    tool_name: str
    success: bool
    permission_decision: PermissionDecision
    execution_status: ExecutionStatus
    output: dict[str, Any] | None = None
    error: str | None = None
    error_category: str | None = None
    latency_ms: float = Field(ge=0.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
