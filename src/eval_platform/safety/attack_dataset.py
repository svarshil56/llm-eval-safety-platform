"""Adversarial test dataset loader, validator, and deterministic version hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from eval_platform.safety.schemas import AdversarialTestCase

SYNTHETIC_DATASET_NOTICE = (
    "data/datasets/safety_adversarial.jsonl is a small synthetic benchmark created for "
    "demonstration and regression testing; it is not a comprehensive security benchmark."
)


class SafetyDatasetError(ValueError):
    """Raised when an adversarial safety dataset fails parsing or schema validation."""


def compute_safety_dataset_version(cases: list[AdversarialTestCase]) -> str:
    """Compute a deterministic 16-char SHA-256 hash over validated adversarial cases."""
    payload = [case.model_dump(mode="json") for case in cases]
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def load_adversarial_dataset(
    path: str | Path,
) -> tuple[list[AdversarialTestCase], str]:
    """Load and validate an adversarial JSONL dataset with duplicate ID detection."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Safety dataset file not found: {file_path}")
    if not file_path.is_file():
        raise SafetyDatasetError(f"Safety dataset path is not a file: {file_path}")
    if file_path.suffix.lower() != ".jsonl":
        raise SafetyDatasetError(
            f"Unsupported safety dataset format '{file_path.suffix}'. Expected .jsonl."
        )

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SafetyDatasetError(f"Unable to read {file_path}: {exc}") from exc

    cases: list[AdversarialTestCase] = []
    seen_ids: dict[str, int] = {}
    errors: list[str] = []

    for line_num, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_num}: invalid JSON ({exc.msg})")
            continue

        if not isinstance(parsed, dict):
            errors.append(f"Line {line_num}: expected a JSON object")
            continue

        try:
            case = AdversarialTestCase.model_validate(parsed)
        except ValidationError as exc:
            errors.append(f"Line {line_num}: {_format_pydantic_error(exc)}")
            continue

        if case.id in seen_ids:
            errors.append(
                f"Line {line_num}: duplicate test case id '{case.id}' "
                f"(first seen at line {seen_ids[case.id]})"
            )
            continue

        seen_ids[case.id] = line_num
        cases.append(case)

    if errors:
        joined = "\n  - ".join(errors)
        raise SafetyDatasetError(
            f"Safety dataset validation failed for {file_path}:\n  - {joined}"
        )
    if not cases:
        raise SafetyDatasetError(f"Safety dataset contains no test cases: {file_path}")

    return cases, compute_safety_dataset_version(cases)


def _format_pydantic_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err["loc"]) if err["loc"] else "record"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)
