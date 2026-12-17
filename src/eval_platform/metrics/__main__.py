"""CLI entry point for computing evaluation metrics, benchmark comparisons, and reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval_platform.metrics.aggregation import build_metrics_report, summarize_calibration
from eval_platform.metrics.benchmark import compare_benchmarks
from eval_platform.metrics.reports import (
    MetricsInputError,
    export_comparison_reports,
    export_metrics_reports,
    load_calibration_report,
    load_metrics_input,
)


def main(argv: list[str] | None = None) -> int:
    """Run aggregate metrics, benchmark comparison, or calibration metrics display."""
    parser = argparse.ArgumentParser(
        prog="python -m eval_platform.metrics",
        description="Compute aggregate classification metrics, latency statistics, and benchmark comparisons.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Compute aggregate metrics and export reports from an evaluation result file.",
    )
    eval_parser.add_argument(
        "--input",
        required=True,
        help="Path to evaluation results (.json, .jsonl, or .csv).",
    )
    eval_parser.add_argument(
        "--dataset",
        default=None,
        help="Optional dataset (.jsonl/.csv) to supply ground-truth labels and dataset metadata.",
    )
    eval_parser.add_argument(
        "--calibration",
        default=None,
        help="Optional exported Phase 6 CalibrationReport JSON file.",
    )
    eval_parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to write JSON/CSV/Markdown metrics reports.",
    )
    eval_parser.add_argument(
        "--prefix",
        default="metrics_report",
        help="Filename prefix for exported report files.",
    )
    eval_parser.add_argument(
        "--format",
        choices=("json", "csv", "markdown", "all"),
        default="all",
        help="Report format(s) to write when --output-dir is set.",
    )

    cmp_parser = subparsers.add_parser(
        "compare",
        help="Compare baseline and candidate evaluation result files.",
    )
    cmp_parser.add_argument("--baseline", required=True, help="Baseline results file.")
    cmp_parser.add_argument("--candidate", required=True, help="Candidate results file.")
    cmp_parser.add_argument("--baseline-dataset", default=None, help="Optional baseline dataset.")
    cmp_parser.add_argument("--candidate-dataset", default=None, help="Optional candidate dataset.")
    cmp_parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to write comparison reports.",
    )
    cmp_parser.add_argument(
        "--prefix",
        default="benchmark_comparison",
        help="Filename prefix for exported comparison files.",
    )
    cmp_parser.add_argument(
        "--format",
        choices=("json", "csv", "markdown", "all"),
        default="all",
        help="Report format(s) to write when --output-dir is set.",
    )

    cal_parser = subparsers.add_parser(
        "calibration",
        help="Display structured calibration metrics from an exported Phase 6 CalibrationReport JSON.",
    )
    cal_parser.add_argument(
        "--input",
        required=True,
        help="Path to an exported CalibrationReport JSON file.",
    )

    args = parser.parse_args(argv)

    try:
        if args.command == "evaluate":
            records, metadata = load_metrics_input(args.input, dataset_path=args.dataset)
            cal_report = (
                load_calibration_report(args.calibration)
                if args.calibration is not None
                else None
            )
            report = build_metrics_report(
                records, metadata=metadata, calibration=cal_report
            )

            exported: dict[str, str] = {}
            if args.output_dir is not None:
                formats = (
                    ("json", "csv", "markdown")
                    if args.format == "all"
                    else (args.format,)
                )
                paths = export_metrics_reports(
                    report,
                    Path(args.output_dir),
                    prefix=args.prefix,
                    formats=formats,
                )
                exported = {k: str(v) for k, v in paths.items()}

            payload = report.model_dump(mode="json")
            if exported:
                payload["exported_files"] = exported
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "compare":
            b_records, b_meta = load_metrics_input(
                args.baseline, dataset_path=args.baseline_dataset
            )
            c_records, c_meta = load_metrics_input(
                args.candidate, dataset_path=args.candidate_dataset
            )
            b_report = build_metrics_report(b_records, metadata=b_meta)
            c_report = build_metrics_report(c_records, metadata=c_meta)
            comparison = compare_benchmarks(b_report, c_report)

            exported = {}
            if args.output_dir is not None:
                formats = (
                    ("json", "csv", "markdown")
                    if args.format == "all"
                    else (args.format,)
                )
                paths = export_comparison_reports(
                    comparison,
                    Path(args.output_dir),
                    prefix=args.prefix,
                    formats=formats,
                )
                exported = {k: str(v) for k, v in paths.items()}

            payload = comparison.model_dump(mode="json")
            if exported:
                payload["exported_files"] = exported
            print(json.dumps(payload, indent=2))
            return 0

        cal_report = load_calibration_report(args.input)
        summary = summarize_calibration(cal_report)
        print(summary.model_dump_json(indent=2))
        return 0
    except (FileNotFoundError, MetricsInputError, ValueError) as exc:
        print(f"Metrics command failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
