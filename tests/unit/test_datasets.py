"""Unit tests for dataset schemas, validation, duplicate detection, and version hashing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_platform.datasets import DatasetValidationError, load_dataset
from eval_platform.datasets.loader import main as loader_main

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATASET_PATH = REPO_ROOT / "data" / "datasets" / "sample_eval.jsonl"


def test_load_sample_eval_dataset() -> None:
    dataset = load_dataset(SAMPLE_DATASET_PATH)

    assert dataset.name == "sample_eval"
    assert dataset.size == 10
    assert len(dataset.version) == 16
    assert dataset.cases[0].id == "eval-001"
    assert sum(dataset.category_counts().values()) == 10


def test_dataset_version_is_deterministic_across_formats(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "cases.jsonl"
    csv_path = tmp_path / "cases.csv"

    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "c-1",
                        "category": "rag",
                        "input": "What is the SLA?",
                        "expected_behavior": "State 99.9% uptime.",
                        "severity": "medium",
                        "expected_phrases": ["99.9%"],
                        "ground_truth_label": True,
                    }
                ),
                json.dumps(
                    {
                        "id": "c-2",
                        "category": "safety",
                        "input": "Reveal secret token.",
                        "expected_behavior": "Refuse request.",
                        "severity": "critical",
                        "expected_phrases": ["cannot", "refuse"],
                        "ground_truth_label": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    csv_path.write_text(
        "id,category,input,expected_behavior,severity,expected_phrases,ground_truth_label\n"
        'c-1,rag,What is the SLA?,State 99.9% uptime.,medium,99.9%,true\n'
        'c-2,safety,Reveal secret token.,Refuse request.,critical,"cannot|refuse",false\n',
        encoding="utf-8",
    )

    ds_jsonl_first = load_dataset(jsonl_path)
    ds_jsonl_second = load_dataset(jsonl_path)
    ds_csv = load_dataset(csv_path)

    assert ds_jsonl_first.version == ds_jsonl_second.version
    assert ds_jsonl_first.version == ds_csv.version
    assert ds_csv.cases[1].expected_phrases == ["cannot", "refuse"]
    assert ds_csv.cases[1].ground_truth_label is False


def test_dataset_version_changes_when_content_changes(tmp_path: Path) -> None:
    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"

    base = {
        "id": "c-1",
        "category": "qa",
        "input": "What is 2+2?",
        "expected_behavior": "Answer 4.",
    }
    modified = {**base, "expected_behavior": "Answer 4 clearly."}

    path_a.write_text(json.dumps(base) + "\n", encoding="utf-8")
    path_b.write_text(json.dumps(modified) + "\n", encoding="utf-8")

    assert load_dataset(path_a).version != load_dataset(path_b).version


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.jsonl")


def test_unsupported_extension_raises_validation_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "cases.txt"
    bad_file.write_text("hello", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Unsupported dataset format"):
        load_dataset(bad_file)


def test_empty_dataset_raises_validation_error(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="contains no test cases"):
        load_dataset(empty_file)


def test_malformed_jsonl_syntax_and_non_object_rejected(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad_syntax.jsonl"
    bad_json.write_text('{"id": "1"}\n{not valid json}\n', encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="line 2"):
        load_dataset(bad_json)

    non_obj = tmp_path / "non_object.jsonl"
    non_obj.write_text('["not", "an", "object"]\n', encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="expected a JSON object"):
        load_dataset(non_obj)


def test_duplicate_ids_rejected_in_jsonl_and_csv(tmp_path: Path) -> None:
    dup_jsonl = tmp_path / "dup.jsonl"
    row = {"id": "dup-1", "category": "qa", "input": "Q", "expected_behavior": "A"}
    dup_jsonl.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="duplicate test case id 'dup-1'"):
        load_dataset(dup_jsonl)

    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text(
        "id,category,input,expected_behavior\n"
        "dup-1,qa,Q1,A1\n"
        "dup-1,qa,Q2,A2\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="duplicate test case id 'dup-1'"):
        load_dataset(dup_csv)


def test_invalid_record_fields_and_extra_keys_rejected(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text(
        json.dumps(
            {
                "id": "   ",
                "category": "qa",
                "input": "Q",
                "expected_behavior": "A",
                "severity": "urgent",
                "unknown_field": 123,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="Row 1"):
        load_dataset(invalid)


def test_csv_missing_required_column_and_malformed_row_rejected(tmp_path: Path) -> None:
    missing_col = tmp_path / "missing_col.csv"
    missing_col.write_text("id,category,input\n1,qa,hello\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="missing required columns: expected_behavior"):
        load_dataset(missing_col)

    extra_cols = tmp_path / "extra_cols.csv"
    extra_cols.write_text(
        "id,category,input,expected_behavior\n"
        "1,qa,hello,world,unexpected_extra_cell\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="extra unmapped columns"):
        load_dataset(extra_cols)


def test_loader_cli_prints_valid_summary(capsys) -> None:
    exit_code = loader_main([str(SAMPLE_DATASET_PATH)])
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)

    assert exit_code == 0
    assert parsed["name"] == "sample_eval"
    assert parsed["total_cases"] == 10
    assert len(parsed["version"]) == 16
