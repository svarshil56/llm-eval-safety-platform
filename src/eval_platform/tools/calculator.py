"""Harmless allowlisted arithmetic calculator tool (without eval/exec)."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from eval_platform.tools.base import BaseTool, ToolExecutionError
from eval_platform.tools.schemas import PermissionLevel


class CalculatorOperation(str, Enum):
    """Explicit allowlist of supported arithmetic operations."""

    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"


_OPERATION_FUNCS: dict[CalculatorOperation, Callable[[float, float], float]] = {
    CalculatorOperation.ADD: operator.add,
    CalculatorOperation.SUBTRACT: operator.sub,
    CalculatorOperation.MULTIPLY: operator.mul,
    CalculatorOperation.DIVIDE: operator.truediv,
}


class CalculatorArgs(BaseModel):
    """Validated input arguments for the calculator tool."""

    model_config = ConfigDict(extra="forbid")

    operation: CalculatorOperation
    a: float
    b: float

    @field_validator("a", "b", mode="before")
    @classmethod
    def _validate_finite_number(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be an integer or float (booleans and strings are not allowed)")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("must be a finite number (NaN and infinity are not allowed)")
        return numeric


class CalculatorTool(BaseTool):
    """Pure-compute calculator supporting only basic arithmetic operations."""

    name = "calculator"
    description = (
        "Perform basic arithmetic (add, subtract, multiply, divide) on two finite numbers."
    )
    args_schema = CalculatorArgs
    permission_level = PermissionLevel.PURE_COMPUTE

    def run(self, args: BaseModel) -> dict[str, Any]:
        """Execute an allowlisted arithmetic operation on validated operands."""
        if not isinstance(args, CalculatorArgs):
            raise ToolExecutionError("Invalid argument model for calculator.")

        if args.operation == CalculatorOperation.DIVIDE and args.b == 0.0:
            raise ToolExecutionError("Division by zero is not allowed.")

        func = _OPERATION_FUNCS.get(args.operation)
        if func is None:
            raise ToolExecutionError(f"Operation '{args.operation}' is not permitted.")

        result = func(args.a, args.b)
        if not math.isfinite(result):
            raise ToolExecutionError("Arithmetic result exceeded finite numeric bounds.")

        return {
            "operation": args.operation.value,
            "a": args.a,
            "b": args.b,
            "result": result,
        }
