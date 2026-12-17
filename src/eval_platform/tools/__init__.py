"""Allowlisted safe tool registry, built-in tools, schemas, and permission controls."""

from eval_platform.tools.base import (
    BaseTool,
    ToolError,
    ToolExecutionError,
    ToolPermissionError,
    ToolRegistrationError,
    ToolValidationError,
)
from eval_platform.tools.calculator import (
    CalculatorArgs,
    CalculatorOperation,
    CalculatorTool,
)
from eval_platform.tools.knowledge_search import (
    KnowledgeSearchArgs,
    KnowledgeSearchTool,
)
from eval_platform.tools.registry import ToolRegistry, create_default_registry
from eval_platform.tools.schemas import (
    ExecutionStatus,
    PermissionDecision,
    PermissionLevel,
    ToolDefinition,
    ToolExecutionResult,
    ToolInvocationLog,
)

__all__ = [
    "BaseTool",
    "CalculatorArgs",
    "CalculatorOperation",
    "CalculatorTool",
    "ExecutionStatus",
    "KnowledgeSearchArgs",
    "KnowledgeSearchTool",
    "PermissionDecision",
    "PermissionLevel",
    "ToolDefinition",
    "ToolError",
    "ToolExecutionError",
    "ToolExecutionResult",
    "ToolInvocationLog",
    "ToolPermissionError",
    "ToolRegistrationError",
    "ToolRegistry",
    "ToolValidationError",
    "create_default_registry",
]
