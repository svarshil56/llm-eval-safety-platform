"""Input loaders and JSON, CSV, and Markdown report exporters for metrics and benchmarks."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval_platform.datasets import DatasetValidationError, load_dataset
from eval_platform.judge.schemas import CalibrationReport
from eval_platform.metrics.schemas import (
    BenchmarkComparison,
    EvaluationRecord,
    GroupMetrics,
    MetricsReport,
    RecordOutcomeStatus,
    RunMetadata,
)


class MetricsInputError(ValueError):
    """Raised when an input results file or calibration file cannot be parsed."""


def load_metrics_input(
    input_path: str | Path,
    *,
    dataset_path: str | Path | None = None,
) -> tuple[list[EvaluationRecord], RunMetadata]:
    """Load evaluation records from JSON, JSONL, or CSV, optionally enriched by a dataset."""
    file_path = Path(input_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Results file not found: {file_path}")
    if not file_path.is_file():
        raise MetricsInputError(f"Results path is not a file: {file_path}")

    dataset_name_override: str | None = None
    dataset_version_override: str | None = None
    ground_truth_map: dict[str, bool | None] = {}

    if dataset_path is not None:
        try:
            dataset = load_dataset(dataset_path)
        except (FileNotFoundError, DatasetValidationError) as exc:
            raise MetricsInputError(f"Failed to load dataset '{dataset_path}': {exc}") from exc
        dataset_name_override = dataset.name
        dataset_version_override = dataset.version
        ground_truth_map = {case.id: case.ground_truth_label for case in dataset.cases}

    suffix = file_path.suffix.lower()
    raw_meta: dict[str, Any] = {}

    if suffix == ".jsonl":
        raw_items = _read_jsonl_items(file_path)
    elif suffix == ".csv":
        raw_items = _read_csv_items(file_path)
    elif suffix == ".json":
        raw_items, raw_meta = _read_json_items(file_path)
    else:
        raise MetricsInputError(
            f"Unsupported results file format '{file_path.suffix}'. Expected .json, .jsonl, or .csv."
        )

    records: list[EvaluationRecord] = []
    for idx, item in enumerate(raw_items, start=1):
        record = _normalize_raw_record(
            item,
            row_index=idx,
            default_dataset_name=raw_meta.get("dataset_name") or dataset_name_override,
            default_dataset_version=raw_meta.get("dataset_version")
            or dataset_version_override,
            ground_truth_map=ground_truth_map,
        )
        records.append(record)

    metadata = RunMetadata(
        run_id=raw_meta.get("run_id") or _single_non_empty(r.run_id for r in records),
        dataset_name=raw_meta.get("dataset_name")
        or dataset_name_override
        or _single_non_empty(r.dataset_name for r in records),
        dataset_version=raw_meta.get("dataset_version")
        or dataset_version_override
        or _single_non_empty(r.dataset_version for r in records),
        provider=raw_meta.get("provider") or _single_non_empty(r.provider for r in records),
        model=raw_meta.get("model") or _single_non_empty(r.model for r in records),
        prompt_version=raw_meta.get("prompt_version")
        or _single_non_empty(r.prompt_version for r in records),
        scorers=sorted({r.scorer_name for r in records if r.scorer_name}),
        source_path=str(file_path),
    )

    return records, metadata


def load_calibration_report(path: str | Path) -> CalibrationReport:
    """Load and validate an exported Phase 6 CalibrationReport JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Calibration report not found: {file_path}")
    if not file_path.is_file():
        raise MetricsInputError(f"Calibration path is not a file: {file_path}")

    try:
        return CalibrationReport.model_validate_json(
            file_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError, ValueError) as exc:
        raise MetricsInputError(
            f"Invalid CalibrationReport JSON in {file_path}: {exc}"
        ) from exc


def export_metrics_reports(
    report: MetricsReport,
    output_dir: str | Path,
    *,
    prefix: str = "metrics_report",
    formats: Iterable[str] = ("json", "csv", "markdown"),
) -> dict[str, Path]:
    """Write a MetricsReport in the requested formats (json, csv, markdown)."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for fmt in formats:
        norm = fmt.strip().lower()
        if norm == "json":
            out_path = target_dir / f"{prefix}.json"
            out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
            written["json"] = out_path
        elif norm == "csv":
            out_path = target_dir / f"{prefix}.csv"
            _write_metrics_csv(report, out_path)
            written["csv"] = out_path
        elif norm in {"md", "markdown"}:
            out_path = target_dir / f"{prefix}.md"
            out_path.write_text(render_metrics_markdown(report), encoding="utf-8")
            written["markdown"] = out_path
        else:
            raise ValueError(f"Unsupported report format '{fmt}'.")

    return written


def export_comparison_reports(
    comparison: BenchmarkComparison,
    output_dir: str | Path,
    *,
    prefix: str = "benchmark_comparison",
    formats: Iterable[str] = ("json", "csv", "markdown"),
) -> dict[str, Path]:
    """Write a BenchmarkComparison in the requested formats (json, csv, markdown)."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for fmt in formats:
        norm = fmt.strip().lower()
        if norm == "json":
            out_path = target_dir / f"{prefix}.json"
            out_path.write_text(
                comparison.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            written["json"] = out_path
        elif norm == "csv":
            out_path = target_dir / f"{prefix}.csv"
            _write_comparison_csv(comparison, out_path)
            written["csv"] = out_path
        elif norm in {"md", "markdown"}:
            out_path = target_dir / f"{prefix}.md"
            out_path.write_text(render_comparison_markdown(comparison), encoding="utf-8")
            written["markdown"] = out_path
        else:
            raise ValueError(f"Unsupported report format '{fmt}'.")

    return written


def render_metrics_markdown(report: MetricsReport) -> str:
    """Render a MetricsReport as human-readable Markdown."""
    meta = report.metadata
    overall = report.overall
    cls = overall.classification
    cm = cls.confusion_matrix
    lat = overall.latency

    lines = [
        "# Evaluation Metrics Report",
        "",
        "## Run & Dataset Metadata",
        f"- **Generated At:** {report.generated_at.isoformat()}",
        f"- **Run ID:** {meta.run_id or 'N/A'}",
        f"- **Dataset:** {meta.dataset_name or 'N/A'} (version: {meta.dataset_version or 'N/A'})",
        f"- **Provider / Model:** {meta.provider or 'N/A'} / {meta.model or 'N/A'}",
        f"- **Prompt Version:** {meta.prompt_version or 'N/A'}",
        f"- **Scorers:** {', '.join(meta.scorers) if meta.scorers else 'N/A'}",
        "",
        "## Overall Summary",
        f"- **Total Examples:** {overall.total_examples}",
        f"- **Completed Examples:** {overall.completed_examples}",
        f"- **Passed / Failed:** {overall.passed_examples} / {overall.failed_examples}",
        f"- **Errored / Skipped:** {overall.errored_examples} / {overall.skipped_examples}",
        f"- **Excluded from Classification:** {overall.excluded_from_classification} "
        f"(unlabeled completed: {overall.unlabeled_completed_examples})",
        f"- **Pass Rate:** {_fmt_pct(overall.pass_rate)}"
        + (
            f" (95% CI: [{overall.pass_rate_ci.lower * 100:.1f}%, {overall.pass_rate_ci.upper * 100:.1f}%])"
            if overall.pass_rate_ci is not None
            else ""
        ),
        f"- **Average Deterministic Score:** {_fmt_num(overall.average_score)}",
        "",
        "## Classification Metrics",
        f"- **Positive Class:** {cm.positive_label}",
        f"- **Negative Class:** {cm.negative_label}",
        "",
        "| Metric | Value | 95% Bootstrap CI |",
        "| --- | --- | --- |",
        f"| Labeled Examples | {cls.labeled_examples} | — |",
        f"| TP / TN / FP / FN | {cm.tp} / {cm.tn} / {cm.fp} / {cm.fn} | — |",
        f"| Precision | {_fmt_num(cls.precision)} | — |",
        f"| Recall | {_fmt_num(cls.recall)} | — |",
        f"| F1-Score | {_fmt_num(cls.f1_score)} | "
        + (
            f"[{overall.f1_ci.lower:.3f}, {overall.f1_ci.upper:.3f}]"
            if overall.f1_ci is not None
            else "N/A"
        )
        + " |",
        f"| Accuracy | {_fmt_num(cls.accuracy)} | "
        + (
            f"[{overall.accuracy_ci.lower:.3f}, {overall.accuracy_ci.upper:.3f}]"
            if overall.accuracy_ci is not None
            else "N/A"
        )
        + " |",
        f"| Specificity | {_fmt_num(cls.specificity)} | — |",
        "",
        "## Latency Statistics (Recorded Test Runs)",
        f"- **Samples / Missing:** {lat.sample_count} / {lat.missing_count}",
        f"- **Min / Mean / Median / P95 / Max (ms):** "
        f"{_fmt_num(lat.min_ms)} / {_fmt_num(lat.mean_ms)} / "
        f"{_fmt_num(lat.median_ms)} / {_fmt_num(lat.p95_ms)} / {_fmt_num(lat.max_ms)}",
        f"- **Note:** {lat.note}",
    ]

    if report.by_scorer:
        lines.extend(
            [
                "",
                "## Per-Scorer Breakdown",
                "",
                "| Scorer | Total | Passed | Failed | Errored | Pass Rate | Accuracy | F1 | Mean Latency (ms) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, grp in report.by_scorer.items():
            lines.append(_group_md_row(name, grp))

    if report.by_dataset:
        lines.extend(
            [
                "",
                "## Per-Dataset Breakdown",
                "",
                "| Dataset | Total | Passed | Failed | Errored | Pass Rate | Accuracy | F1 | Mean Latency (ms) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, grp in report.by_dataset.items():
            lines.append(_group_md_row(name, grp))

    if report.calibration is not None:
        cal = report.calibration
        lines.extend(
            [
                "",
                "## Judge Calibration Summary (Separate from Classification Accuracy)",
                f"- **Calibration Dataset:** {cal.dataset_path}",
                f"- **Judge:** {cal.judge_model} (`{cal.evaluation_method}`)",
                f"- **Evaluated / Failed:** {cal.evaluated_examples} / {cal.failed_examples}",
                f"- **Comparable Groundedness / N/A:** "
                f"{cal.comparable_groundedness_examples} / {cal.not_applicable_groundedness_examples}",
                f"- **Overall Exact Agreement Rate:** {_fmt_pct(cal.overall_exact_agreement_rate)}",
                f"- **Significant Disagreements:** {cal.significant_disagreement_count}",
                "",
                "| Dimension | Comparable | N/A | MAE | Exact Agreements | Exact Rate | Within-1 Rate |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for dim_name, dim in cal.dimensions.items():
            lines.append(
                f"| {dim_name} | {dim.comparable_count} | {dim.not_applicable_count} | "
                f"{_fmt_num(dim.mae)} | {dim.exact_agreements} | "
                f"{_fmt_pct(dim.exact_agreement_rate)} | {_fmt_pct(dim.within_one_agreement_rate)} |"
            )

    if report.warnings:
        lines.extend(["", "## Warnings"])
        for warning in report.warnings:
            lines.append(f"- {warning}")

    return "\n".join(lines) + "\n"


def render_comparison_markdown(comparison: BenchmarkComparison) -> str:
    """Render a BenchmarkComparison as human-readable Markdown."""
    b_meta = comparison.baseline_metadata
    c_meta = comparison.candidate_metadata
    b = comparison.baseline_metrics
    c = comparison.candidate_metrics
    d = comparison.deltas

    lines = [
        "# Benchmark Comparison Report",
        "",
        f"- **Generated At:** {comparison.generated_at.isoformat()}",
        f"- **Fair Comparison:** {'Yes' if comparison.fair_comparison else 'No (see warnings)'}",
        f"- **Baseline:** run={b_meta.run_id or 'N/A'}, dataset={b_meta.dataset_name or 'N/A'} "
        f"({b_meta.dataset_version or 'N/A'}), model={b_meta.provider or 'N/A'}/{b_meta.model or 'N/A'} "
        f"({b_meta.prompt_version or 'N/A'})",
        f"- **Candidate:** run={c_meta.run_id or 'N/A'}, dataset={c_meta.dataset_name or 'N/A'} "
        f"({c_meta.dataset_version or 'N/A'}), model={c_meta.provider or 'N/A'}/{c_meta.model or 'N/A'} "
        f"({c_meta.prompt_version or 'N/A'})",
        "",
        "| Metric | Baseline | Candidate | Delta (Candidate - Baseline) |",
        "| --- | ---: | ---: | ---: |",
        f"| Total Examples | {b.total_examples} | {c.total_examples} | {d.total_examples_delta:+d} |",
        f"| Errored + Skipped | {b.errored_examples + b.skipped_examples} | {c.errored_examples + c.skipped_examples} | {d.error_count_delta:+d} |",
        f"| Pass Rate | {_fmt_num(b.pass_rate)} | {_fmt_num(c.pass_rate)} | {_fmt_delta(d.pass_rate_delta)} |",
        f"| Accuracy | {_fmt_num(b.classification.accuracy)} | {_fmt_num(c.classification.accuracy)} | {_fmt_delta(d.accuracy_delta)} |",
        f"| Precision | {_fmt_num(b.classification.precision)} | {_fmt_num(c.classification.precision)} | {_fmt_delta(d.precision_delta)} |",
        f"| Recall | {_fmt_num(b.classification.recall)} | {_fmt_num(c.classification.recall)} | {_fmt_delta(d.recall_delta)} |",
        f"| F1-Score | {_fmt_num(b.classification.f1_score)} | {_fmt_num(c.classification.f1_score)} | {_fmt_delta(d.f1_delta)} |",
        f"| Specificity | {_fmt_num(b.classification.specificity)} | {_fmt_num(c.classification.specificity)} | {_fmt_delta(d.specificity_delta)} |",
        f"| Mean Latency (ms) | {_fmt_num(b.latency.mean_ms)} | {_fmt_num(c.latency.mean_ms)} | {_fmt_delta(d.mean_latency_ms_delta)} |",
    ]

    if comparison.warnings:
        lines.extend(["", "## Warnings"])
        for warning in comparison.warnings:
            lines.append(f"- {warning}")

    return "\n".join(lines) + "\n"


def _write_metrics_csv(report: MetricsReport, out_path: Path) -> None:
    fieldnames = [
        "section",
        "group_name",
        "total_examples",
        "completed_examples",
        "passed_examples",
        "failed_examples",
        "errored_examples",
        "skipped_examples",
        "labeled_examples",
        "tp",
        "tn",
        "fp",
        "fn",
        "pass_rate",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(_group_csv_row("overall", report.overall))
        for name, grp in report.by_scorer.items():
            writer.writerow(_group_csv_row("scorer", grp, override_name=name))
        for name, grp in report.by_dataset.items():
            writer.writerow(_group_csv_row("dataset", grp, override_name=name))


def _write_comparison_csv(comparison: BenchmarkComparison, out_path: Path) -> None:
    fieldnames = ["metric", "baseline", "candidate", "delta"]
    b = comparison.baseline_metrics
    c = comparison.candidate_metrics
    d = comparison.deltas
    rows = [
        ("total_examples", b.total_examples, c.total_examples, d.total_examples_delta),
        (
            "error_count",
            b.errored_examples + b.skipped_examples,
            c.errored_examples + c.skipped_examples,
            d.error_count_delta,
        ),
        ("pass_rate", b.pass_rate, c.pass_rate, d.pass_rate_delta),
        ("accuracy", b.classification.accuracy, c.classification.accuracy, d.accuracy_delta),
        ("precision", b.classification.precision, c.classification.precision, d.precision_delta),
        ("recall", b.classification.recall, c.classification.recall, d.recall_delta),
        ("f1_score", b.classification.f1_score, c.classification.f1_score, d.f1_delta),
        ("specificity", b.classification.specificity, c.classification.specificity, d.specificity_delta),
        ("mean_latency_ms", b.latency.mean_ms, c.latency.mean_ms, d.mean_latency_ms_delta),
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for metric, b_val, c_val, d_val in rows:
            writer.writerow(
                {
                    "metric": metric,
                    "baseline": "" if b_val is None else b_val,
                    "candidate": "" if c_val is None else c_val,
                    "delta": "" if d_val is None else d_val,
                }
            )


def _group_csv_row(
    section: str, grp: GroupMetrics, *, override_name: str | None = None
) -> dict[str, Any]:
    cls = grp.classification
    cm = cls.confusion_matrix
    return {
        "section": section,
        "group_name": override_name or grp.group_name,
        "total_examples": grp.total_examples,
        "completed_examples": grp.completed_examples,
        "passed_examples": grp.passed_examples,
        "failed_examples": grp.failed_examples,
        "errored_examples": grp.errored_examples,
        "skipped_examples": grp.skipped_examples,
        "labeled_examples": cls.labeled_examples,
        "tp": cm.tp,
        "tn": cm.tn,
        "fp": cm.fp,
        "fn": cm.fn,
        "pass_rate": "" if grp.pass_rate is None else grp.pass_rate,
        "accuracy": "" if cls.accuracy is None else cls.accuracy,
        "precision": "" if cls.precision is None else cls.precision,
        "recall": "" if cls.recall is None else cls.recall,
        "f1_score": "" if cls.f1_score is None else cls.f1_score,
        "specificity": "" if cls.specificity is None else cls.specificity,
        "mean_latency_ms": "" if grp.latency.mean_ms is None else grp.latency.mean_ms,
        "median_latency_ms": "" if grp.latency.median_ms is None else grp.latency.median_ms,
        "p95_latency_ms": "" if grp.latency.p95_ms is None else grp.latency.p95_ms,
    }


def _group_md_row(name: str, grp: GroupMetrics) -> str:
    cls = grp.classification
    return (
        f"| {name} | {grp.total_examples} | {grp.passed_examples} | "
        f"{grp.failed_examples} | {grp.errored_examples} | "
        f"{_fmt_pct(grp.pass_rate)} | {_fmt_num(cls.accuracy)} | "
        f"{_fmt_num(cls.f1_score)} | {_fmt_num(grp.latency.mean_ms)} |"
    )


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}".rstrip("0").rstrip(".") if value != 0 else "0"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _fmt_delta(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:+.4f}".rstrip("0").rstrip(".") if value != 0 else "+0"


def _read_jsonl_items(file_path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    text = file_path.read_text(encoding="utf-8")
    for line_num, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise MetricsInputError(
                f"Invalid JSON in {file_path} at line {line_num}: {exc.msg}"
            ) from exc
        if not isinstance(parsed, dict):
            raise MetricsInputError(
                f"Record in {file_path} at line {line_num} must be a JSON object."
            )
        items.append(parsed)
    return items


def _read_csv_items(file_path: Path) -> list[dict[str, Any]]:
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise MetricsInputError(f"CSV file has no header: {file_path}")
        return [dict(row) for row in reader]


def _read_json_items(file_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        parsed = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MetricsInputError(f"Invalid JSON in {file_path}: {exc}") from exc

    if isinstance(parsed, list):
        if not all(isinstance(item, dict) for item in parsed):
            raise MetricsInputError(f"All items in {file_path} must be JSON objects.")
        return parsed, {}

    if isinstance(parsed, dict):
        meta = {
            key: parsed.get(key)
            for key in ("run_id", "dataset_name", "dataset_version", "provider", "model", "prompt_version")
            if parsed.get(key) is not None
        }
        for key in ("results", "records"):
            if key in parsed:
                seq = parsed[key]
                if not isinstance(seq, list) or not all(isinstance(item, dict) for item in seq):
                    raise MetricsInputError(
                        f"'{key}' in {file_path} must be a list of JSON objects."
                    )
                return seq, meta

    raise MetricsInputError(
        f"Unsupported JSON structure in {file_path}: expected a list of records or object with 'results'/'records'."
    )


def _normalize_raw_record(
    raw: dict[str, Any],
    *,
    row_index: int,
    default_dataset_name: str | None,
    default_dataset_version: str | None,
    ground_truth_map: dict[str, bool | None],
) -> EvaluationRecord:
    test_case_id = str(raw.get("test_case_id") or raw.get("id") or f"row-{row_index}")
    status_raw = str(raw.get("status") or "completed").strip().lower()
    try:
        status = RecordOutcomeStatus(status_raw)
    except ValueError as exc:
        raise MetricsInputError(
            f"Row {row_index}: invalid status '{status_raw}'."
        ) from exc

    predicted = _parse_optional_bool(
        raw.get("predicted_passed") if "predicted_passed" in raw else raw.get("passed"),
        row_index,
        "predicted_passed/passed",
    )
    if status != RecordOutcomeStatus.COMPLETED:
        predicted = None

    expected = _parse_optional_bool(
        raw.get("expected_passed")
        if "expected_passed" in raw
        else raw.get("ground_truth_label"),
        row_index,
        "expected_passed/ground_truth_label",
    )
    if expected is None and test_case_id in ground_truth_map:
        expected = ground_truth_map[test_case_id]

    score = _parse_optional_float(raw.get("score"), row_index, "score")
    if status != RecordOutcomeStatus.COMPLETED:
        score = None
    latency_ms = _parse_optional_float(raw.get("latency_ms"), row_index, "latency_ms")

    return EvaluationRecord(
        run_id=_opt_str(raw.get("run_id")),
        test_case_id=test_case_id,
        dataset_name=_opt_str(raw.get("dataset_name")) or default_dataset_name,
        dataset_version=_opt_str(raw.get("dataset_version")) or default_dataset_version,
        category=_opt_str(raw.get("category")),
        scorer_name=_opt_str(raw.get("scorer_name")),
        status=status,
        predicted_passed=predicted,
        expected_passed=expected,
        score=score,
        latency_ms=latency_ms,
        provider=_opt_str(raw.get("provider")),
        model=_opt_str(raw.get("model")),
        prompt_version=_opt_str(raw.get("prompt_version")),
    )


def _parse_optional_bool(value: Any, row_index: int, field_name: str) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "pass", "passed"}:
            return True
        if lowered in {"false", "0", "no", "fail", "failed"}:
            return False
    raise MetricsInputError(
        f"Row {row_index}: invalid boolean value {value!r} for '{field_name}'."
    )


def _parse_optional_float(value: Any, row_index: int, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise MetricsInputError(f"Row {row_index}: invalid float {value!r} for '{field_name}'.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise MetricsInputError(
            f"Row {row_index}: invalid float {value!r} for '{field_name}'."
        ) from exc


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _single_non_empty(values) -> str | None:
    unique = {val for val in values if val}
    if len(unique) == 1:
        return next(iter(unique))
    return None
