"""JSONL and CSV dataset loader with schema validation, duplicate detection, and versioning."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval_platform.datasets.schemas import Dataset, TestCase

REQUIRED_COLUMNS = ("id", "category", "input", "expected_behavior")


class DatasetValidationError(ValueError):
    """Raised when a dataset file cannot be read or fails structural/record validation."""


def compute_dataset_version(cases: list[TestCase]) -> str:
    """Compute a deterministic SHA-256 short hash over canonicalized test cases."""
    canonical_payload = [case.model_dump(mode="json") for case in cases]
    encoded = json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def load_dataset(path: str | Path, name: str | None = None) -> Dataset:
    """Load and validate a JSONL or CSV evaluation dataset."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    if not file_path.is_file():
        raise DatasetValidationError(f"Dataset path is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        raw_records = _read_jsonl(file_path)
    elif suffix == ".csv":
        raw_records = _read_csv(file_path)
    else:
        raise DatasetValidationError(
            f"Unsupported dataset format '{file_path.suffix}'. Expected .jsonl or .csv."
        )

    if not raw_records:
        raise DatasetValidationError(f"Dataset file contains no test cases: {file_path}")

    cases: list[TestCase] = []
    seen_ids: dict[str, int] = {}
    errors: list[str] = []

    for row_number, record in raw_records:
        try:
            case = TestCase.model_validate(record)
        except ValidationError as exc:
            errors.append(f"Row {row_number}: {_format_pydantic_error(exc)}")
            continue

        if case.id in seen_ids:
            errors.append(
                f"Row {row_number}: duplicate test case id '{case.id}' (first seen at row {seen_ids[case.id]})"
            )
            continue

        seen_ids[case.id] = row_number
        cases.append(case)

    if errors:
        joined = "\n  - ".join(errors)
        raise DatasetValidationError(f"Dataset validation failed for {file_path}:\n  - {joined}")

    dataset_name = name.strip() if name and name.strip() else file_path.stem
    return Dataset(
        name=dataset_name,
        source_path=file_path,
        version=compute_dataset_version(cases),
        cases=cases,
    )


def _read_jsonl(file_path: Path) -> list[tuple[int, dict[str, Any]]]:
    records: list[tuple[int, dict[str, Any]]] = []
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetValidationError(f"Unable to read JSONL file {file_path}: {exc}") from exc

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"Invalid JSON in {file_path} at line {line_number}: {exc.msg}"
            ) from exc

        if not isinstance(parsed, dict):
            raise DatasetValidationError(
                f"Malformed record in {file_path} at line {line_number}: expected a JSON object"
            )
        records.append((line_number, parsed))

    return records


def _read_csv(file_path: Path) -> list[tuple[int, dict[str, Any]]]:
    try:
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DatasetValidationError(f"CSV file has no header row: {file_path}")

            cleaned_headers = [header.strip() if header is not None else "" for header in reader.fieldnames]
            missing_columns = [col for col in REQUIRED_COLUMNS if col not in cleaned_headers]
            if missing_columns:
                raise DatasetValidationError(
                    f"CSV file {file_path} is missing required columns: {', '.join(missing_columns)}"
                )

            records: list[tuple[int, dict[str, Any]]] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise DatasetValidationError(
                        f"Malformed CSV row in {file_path} at line {row_number}: extra unmapped columns"
                    )
                normalized = _normalize_csv_row(row, row_number)
                records.append((row_number, normalized))
            return records
    except csv.Error as exc:
        raise DatasetValidationError(f"Unable to parse CSV file {file_path}: {exc}") from exc
    except OSError as exc:
        raise DatasetValidationError(f"Unable to read CSV file {file_path}: {exc}") from exc


def _normalize_csv_row(row: dict[str, str | None], row_number: int) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for raw_key, raw_value in row.items():
        key = raw_key.strip()
        value = raw_value.strip() if raw_value is not None else ""

        if key in REQUIRED_COLUMNS:
            normalized[key] = value
        elif key in {"severity", "expected_answer"}:
            normalized[key] = value or None
        elif key == "expected_phrases":
            normalized[key] = _parse_csv_phrases(value, row_number)
        elif key == "ground_truth_label":
            normalized[key] = _parse_csv_bool(value, row_number)
        elif key == "metadata":
            normalized[key] = _parse_csv_metadata(value, row_number)
        else:
            normalized[key] = value

    return normalized


def _parse_csv_phrases(value: str, row_number: int) -> list[str]:
    if not value:
        return []
    if value.startswith("["):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"Row {row_number}: invalid JSON list in 'expected_phrases': {exc.msg}"
            ) from exc
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise DatasetValidationError(
                f"Row {row_number}: 'expected_phrases' JSON must be a list of strings"
            )
        return parsed
    return [part.strip() for part in value.split("|") if part.strip()]


def _parse_csv_bool(value: str, row_number: int) -> bool | None:
    if not value:
        return None
    lowered = value.lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise DatasetValidationError(
        f"Row {row_number}: invalid boolean '{value}' for 'ground_truth_label'"
    )


def _parse_csv_metadata(value: str, row_number: int) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(
            f"Row {row_number}: invalid JSON object in 'metadata': {exc.msg}"
        ) from exc
    if not isinstance(parsed, dict):
        raise DatasetValidationError(f"Row {row_number}: 'metadata' must be a JSON object")
    return parsed


def _format_pydantic_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err["loc"]) if err["loc"] else "record"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to validate a dataset file and print its summary."""
    parser = argparse.ArgumentParser(description="Validate and inspect an evaluation dataset.")
    parser.add_argument("path", help="Path to a .jsonl or .csv dataset file")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.path)
    summary = {
        "name": dataset.name,
        "source_path": str(dataset.source_path),
        "version": dataset.version,
        "total_cases": dataset.size,
        "categories": dataset.category_counts(),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
