"""CLI entry point for SQLite persistence, experiment tracking, comparisons, and reports."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from eval_platform.config import get_settings
from eval_platform.storage import (
    DuplicateRecordError,
    IncompatibleComparisonError,
    RecordNotFoundError,
    ReportPathError,
    RunStatus,
    RunType,
    StorageError,
    StorageService,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval_platform.storage",
        description=(
            "SQLite persistence, experiment tracking, run comparison, and report "
            "management CLI."
        ),
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite database path override (defaults to DATABASE_PATH).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # init
    subparsers.add_parser("init", help="Initialize the SQLite database and schema.")

    # runs
    runs_parser = subparsers.add_parser("runs", help="Manage persisted evaluation runs.")
    runs_sub = runs_parser.add_subparsers(dest="runs_command", required=True)

    runs_list = runs_sub.add_parser("list", help="List recent evaluation runs.")
    runs_list.add_argument("--dataset", default=None, help="Filter by dataset name.")
    runs_list.add_argument("--model", default=None, help="Filter by model name.")
    runs_list.add_argument("--provider", default=None, help="Filter by provider name.")
    runs_list.add_argument(
        "--status",
        choices=[item.value for item in RunStatus],
        default=None,
        help="Filter by run status.",
    )
    runs_list.add_argument(
        "--run-type",
        choices=[item.value for item in RunType],
        default=None,
        help="Filter by run type.",
    )
    runs_list.add_argument("--experiment-id", default=None, help="Filter by experiment ID.")
    runs_list.add_argument("--limit", type=int, default=50, help="Maximum rows to return.")

    runs_show = runs_sub.add_parser("show", help="Show a persisted run and its results.")
    runs_show.add_argument("--run-id", required=True, help="Run ID to inspect.")
    runs_show.add_argument(
        "--include-results",
        action="store_true",
        default=True,
        help="Include per-case results (default: true).",
    )
    runs_show.add_argument(
        "--summary-only",
        action="store_true",
        help="Omit individual per-case results.",
    )

    runs_delete = runs_sub.add_parser("delete", help="Delete a persisted run.")
    runs_delete.add_argument("--run-id", required=True, help="Run ID to delete.")

    # safety-runs
    safety_parser = subparsers.add_parser(
        "safety-runs",
        help="Manage persisted safety and adversarial runs.",
    )
    safety_sub = safety_parser.add_subparsers(dest="safety_command", required=True)

    safety_list = safety_sub.add_parser("list", help="List recent safety runs.")
    safety_list.add_argument("--dataset", default=None, help="Filter by dataset name.")
    safety_list.add_argument("--model", default=None, help="Filter by model name.")
    safety_list.add_argument("--provider", default=None, help="Filter by provider name.")
    safety_list.add_argument("--experiment-id", default=None, help="Filter by experiment ID.")
    safety_list.add_argument("--limit", type=int, default=50, help="Maximum rows to return.")

    safety_show = safety_sub.add_parser("show", help="Show a persisted safety run.")
    safety_show.add_argument("--run-id", required=True, help="Safety run ID to inspect.")
    safety_show.add_argument(
        "--summary-only",
        action="store_true",
        help="Omit individual safety test case results.",
    )

    safety_delete = safety_sub.add_parser("delete", help="Delete a persisted safety run.")
    safety_delete.add_argument("--run-id", required=True, help="Safety run ID to delete.")

    # experiments
    exp_parser = subparsers.add_parser("experiments", help="Manage tracked experiments.")
    exp_sub = exp_parser.add_subparsers(dest="exp_command", required=True)

    exp_create = exp_sub.add_parser("create", help="Create a new experiment.")
    exp_create.add_argument("--name", required=True, help="Experiment name.")
    exp_create.add_argument("--description", default="", help="Experiment description.")
    exp_create.add_argument("--dataset", default=None, help="Target dataset name.")
    exp_create.add_argument("--provider", default=None, help="LLM provider name.")
    exp_create.add_argument("--model", default=None, help="Model name.")
    exp_create.add_argument("--prompt-version", default=None, help="Prompt version tag.")
    exp_create.add_argument(
        "--scorers",
        nargs="*",
        default=[],
        help="List of scorer names associated with the experiment.",
    )
    exp_create.add_argument(
        "--config",
        default=None,
        help="Optional JSON object with extra experiment configuration metadata.",
    )
    exp_create.add_argument(
        "--experiment-id",
        default=None,
        help="Optional explicit experiment ID.",
    )

    exp_list = exp_sub.add_parser("list", help="List tracked experiments.")
    exp_list.add_argument("--limit", type=int, default=50, help="Maximum rows to return.")

    exp_show = exp_sub.add_parser("show", help="Show an experiment and associated runs.")
    exp_show.add_argument("--experiment-id", required=True, help="Experiment ID to inspect.")

    # compare
    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare two historical runs or the latest two runs of an experiment.",
    )
    compare_parser.add_argument("--baseline", default=None, help="Baseline run ID.")
    compare_parser.add_argument("--candidate", default=None, help="Candidate run ID.")
    compare_parser.add_argument(
        "--experiment-id",
        default=None,
        help="Compare runs within an experiment (defaults to its two most recent runs).",
    )

    # reports
    reports_parser = subparsers.add_parser(
        "reports",
        help="Generate, list, and inspect persisted reports.",
    )
    reports_sub = reports_parser.add_subparsers(dest="reports_command", required=True)

    reports_list = reports_sub.add_parser("list", help="List persisted reports.")
    reports_list.add_argument("--run-id", default=None, help="Filter by run ID.")
    reports_list.add_argument("--report-type", default=None, help="Filter by report type.")
    reports_list.add_argument("--limit", type=int, default=50, help="Maximum rows to return.")

    reports_show = reports_sub.add_parser("show", help="Show stored report metadata.")
    reports_show.add_argument("--report-id", required=True, help="Report ID to inspect.")

    reports_export = reports_sub.add_parser(
        "export",
        help="Generate and persist JSON/CSV/Markdown reports for a stored run.",
    )
    reports_export.add_argument("--run-id", required=True, help="Stored run or safety run ID.")
    reports_export.add_argument(
        "--output-dir",
        default="reports",
        help="Output directory where report files will be written.",
    )
    reports_export.add_argument(
        "--formats",
        nargs="+",
        choices=["json", "csv", "markdown"],
        default=["json", "csv", "markdown"],
        help="Report formats to generate.",
    )
    reports_export.add_argument(
        "--prefix",
        default=None,
        help="Optional filename prefix (defaults to run ID).",
    )
    reports_export.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing report files at the target paths.",
    )

    return parser


def _parse_json_config(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--config must be a JSON object.")
    return parsed


def main(argv: list[str] | None = None) -> int:
    """Execute SQLite storage, experiment, comparison, and report commands."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    try:
        storage = StorageService.from_settings(settings, db_path=args.db_path)

        if args.command == "init":
            version = storage.initialize()
            print(
                json.dumps(
                    {
                        "database_path": str(storage.db.db_path),
                        "schema_version": version,
                        "status": "initialized",
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "runs":
            if args.runs_command == "list":
                runs = storage.runs.list_runs(
                    dataset_name=args.dataset,
                    model=args.model,
                    provider=args.provider,
                    status=RunStatus(args.status) if args.status else None,
                    run_type=RunType(args.run_type) if args.run_type else None,
                    experiment_id=args.experiment_id,
                    limit=args.limit,
                )
                print(json.dumps([r.model_dump(mode="json") for r in runs], indent=2))
                return 0
            if args.runs_command == "show":
                run = storage.runs.get_run(args.run_id)
                payload: dict[str, Any] = {"run": run.model_dump(mode="json")}
                if not args.summary_only:
                    results = storage.runs.get_results(args.run_id)
                    payload["results"] = [item.model_dump(mode="json") for item in results]
                print(json.dumps(payload, indent=2))
                return 0
            if args.runs_command == "delete":
                storage.runs.delete_run(args.run_id)
                print(json.dumps({"deleted_run_id": args.run_id}, indent=2))
                return 0

        if args.command == "safety-runs":
            if args.safety_command == "list":
                runs = storage.safety_runs.list_safety_runs(
                    dataset_name=args.dataset,
                    model=args.model,
                    provider=args.provider,
                    experiment_id=args.experiment_id,
                    limit=args.limit,
                )
                print(json.dumps([r.model_dump(mode="json") for r in runs], indent=2))
                return 0
            if args.safety_command == "show":
                run = storage.safety_runs.get_safety_run(args.run_id)
                payload = {"safety_run": run.model_dump(mode="json")}
                if not args.summary_only:
                    results = storage.safety_runs.get_safety_results(args.run_id)
                    payload["results"] = [item.model_dump(mode="json") for item in results]
                print(json.dumps(payload, indent=2))
                return 0
            if args.safety_command == "delete":
                storage.safety_runs.delete_safety_run(args.run_id)
                print(json.dumps({"deleted_safety_run_id": args.run_id}, indent=2))
                return 0

        if args.command == "experiments":
            if args.exp_command == "create":
                config = _parse_json_config(args.config)
                experiment = storage.experiments.create(
                    name=args.name,
                    description=args.description,
                    dataset_name=args.dataset,
                    provider=args.provider,
                    model=args.model,
                    prompt_version=args.prompt_version,
                    scorers=args.scorers,
                    config=config,
                    experiment_id=args.experiment_id,
                )
                print(experiment.model_dump_json(indent=2))
                return 0
            if args.exp_command == "list":
                experiments = storage.experiments.list_experiments(limit=args.limit)
                print(json.dumps([e.model_dump(mode="json") for e in experiments], indent=2))
                return 0
            if args.exp_command == "show":
                experiment = storage.experiments.get(args.experiment_id)
                eval_runs = storage.runs.list_runs(experiment_id=args.experiment_id, limit=100)
                safety_runs = storage.safety_runs.list_safety_runs(
                    experiment_id=args.experiment_id,
                    limit=100,
                )
                print(
                    json.dumps(
                        {
                            "experiment": experiment.model_dump(mode="json"),
                            "evaluation_runs": [r.model_dump(mode="json") for r in eval_runs],
                            "safety_runs": [r.model_dump(mode="json") for r in safety_runs],
                        },
                        indent=2,
                    )
                )
                return 0

        if args.command == "compare":
            if args.experiment_id:
                comparison = storage.compare_experiment_runs(
                    args.experiment_id,
                    baseline_run_id=args.baseline,
                    candidate_run_id=args.candidate,
                )
            elif args.baseline and args.candidate:
                comparison = storage.compare_runs(args.baseline, args.candidate)
            else:
                parser.error(
                    "compare requires either --baseline and --candidate, or --experiment-id."
                )
                return 2
            print(comparison.model_dump_json(indent=2))
            return 0

        if args.command == "reports":
            if args.reports_command == "list":
                reports = storage.reports.list_reports(
                    run_id=args.run_id,
                    report_type=args.report_type,
                    limit=args.limit,
                )
                print(json.dumps([r.model_dump(mode="json") for r in reports], indent=2))
                return 0
            if args.reports_command == "show":
                report = storage.reports.get_report(args.report_id)
                print(report.model_dump_json(indent=2))
                return 0
            if args.reports_command == "export":
                created = storage.generate_reports(
                    args.run_id,
                    args.output_dir,
                    formats=tuple(args.formats),
                    overwrite=args.overwrite,
                    prefix=args.prefix,
                )
                print(json.dumps([r.model_dump(mode="json") for r in created], indent=2))
                return 0

    except (
        DuplicateRecordError,
        RecordNotFoundError,
        IncompatibleComparisonError,
        ReportPathError,
        StorageError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"Storage operation failed: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
