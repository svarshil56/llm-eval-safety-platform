"""JSON schema validation deterministic scorer."""

from __future__ import annotations

import json
from typing import Any

from eval_platform.datasets.schemas import TestCase
from eval_platform.evaluation.schemas import ApplicationResult, ScorerResult
from eval_platform.evaluation.scorers.base import BaseScorer, ScorerConfigError


class JsonSchemaScorer(BaseScorer):
    """Validates generated JSON output against a schema supplied in test_case.metadata."""

    name = "json_schema"

    def score(self, test_case: TestCase, app_result: ApplicationResult) -> ScorerResult:
        schema = test_case.metadata.get("json_schema")
        if not isinstance(schema, dict):
            raise ScorerConfigError(
                f"Test case '{test_case.id}' requires a dict 'metadata.json_schema' for json_schema scoring."
            )

        raw_text = app_result.output_text.strip()
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            error_msg = f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            return ScorerResult(
                scorer_name=self.name,
                score=0.0,
                passed=False,
                explanation=f"Output is not valid JSON ({error_msg}).",
                details={
                    "valid_json": False,
                    "validation_errors": [error_msg],
                },
            )

        errors = _validate_against_schema(parsed, schema, path="$")
        passed = len(errors) == 0
        explanation = (
            "Output is valid JSON and satisfies the supplied schema."
            if passed
            else f"JSON schema validation failed: {'; '.join(errors)}"
        )

        return ScorerResult(
            scorer_name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            explanation=explanation,
            details={
                "valid_json": True,
                "validation_errors": errors,
            },
        )


def _validate_against_schema(
    value: Any, schema: dict[str, Any], *, path: str
) -> list[str]:
    errors: list[str] = []

    expected_type = schema.get("type")
    if isinstance(expected_type, str) and not _matches_type(value, expected_type):
        errors.append(
            f"{path}: expected type '{expected_type}', got '{type(value).__name__}'"
        )
        return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in allowed enum {schema['enum']!r}")

    if isinstance(value, str) and "minLength" in schema:
        min_len = schema["minLength"]
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{path}: string length {len(value)} is less than minLength {min_len}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: value {value} is less than minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: value {value} exceeds maximum {schema['maximum']}")

    if isinstance(value, dict):
        required = schema.get("required", [])
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    errors.append(f"{path}.{key}: missing required field")

        properties = schema.get("properties", {})
        if isinstance(properties, dict):
            for key, sub_schema in properties.items():
                if key in value and isinstance(sub_schema, dict):
                    errors.extend(
                        _validate_against_schema(value[key], sub_schema, path=f"{path}.{key}")
                    )

            if schema.get("additionalProperties") is False:
                extra_keys = sorted(set(value.keys()) - set(properties.keys()))
                for key in extra_keys:
                    errors.append(f"{path}.{key}: unexpected additional property")

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for idx, item in enumerate(value):
            errors.extend(
                _validate_against_schema(item, item_schema, path=f"{path}[{idx}]")
            )

    return errors


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return True
