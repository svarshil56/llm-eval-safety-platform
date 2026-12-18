"""CLI entry point for running deterministic evaluations on a dataset."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from eval_platform.config import get_settings
from eval_platform.datasets import DatasetValidationError
from eval_platform.evaluation.repeated import run_repeated_evaluation
from eval_platform.evaluation.runner import EvaluationRunner
from eval_platform.providers import ProviderError
from eval_platform.rag import DocumentLoadError
from eval_platform.storage import StorageError, StorageService


def main(argv: list[str] | None = None) -> int:
    """Run an evaluation dataset and print a concise summary with report file locations."""
    parser = argparse.ArgumentParser(
        description="Run deterministic evaluation over a test dataset."
    )
    parser.add_argument(
        "--dataset",
        default="data/datasets/phase5_eval.jsonl",
        help="Path to a .jsonl or .csv evaluation dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where JSONL and CSV result files will be written.",
    )
    parser.add_argument(
        "--kb-dir",
        default=None,
        help="Optional knowledge-base directory override for RAG/tool cases.",
    )
    parser.add_argument(
        "--persist",
        action="store_true",
        help="Persist run metadata, per-case results, and aggregate metrics to SQLite.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite database path override when --persist is used.",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional experiment ID to associate with the persisted run.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional human-readable run name when --persist is used.",
    )
    parser.add_argument(
        "--logprobs",
        action="store_true",
        help="Request token logprobs from supporting real providers for confidence calibration.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Run dataset N times (>=2 measures variance and case flakiness).",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    try:
        runner = EvaluationRunner.from_settings(
            settings,
            knowledge_base_dir=args.kb_dir,
            output_dir=Path(args.output_dir),
            enable_logprobs=args.logprobs,
        )
        if args.repeats >= 2:
            rep_summary = run_repeated_evaluation(
                runner, args.dataset, repeats=args.repeats, save_results=False
            )
            print(rep_summary.model_dump_json(indent=2))
            return 0
        summary = runner.run(args.dataset, save_results=True)
        persisted_db: str | None = None
        if args.persist:
            storage = StorageService.from_settings(settings, db_path=args.db_path)
            storage.persist_evaluation_run(
                summary,
                run_name=args.run_name,
                experiment_id=args.experiment_id,
            )
            persisted_db = str(storage.db.db_path)
    except (
        FileNotFoundError,
        DatasetValidationError,
        DocumentLoadError,
        ProviderError,
        StorageError,
    ) as exc:
        print(f"Evaluation failed to start: {exc}", file=sys.stderr)
        return 1

    concise = {
        "run_id": summary.run_id,
        "dataset_name": summary.dataset_name,
        "dataset_version": summary.dataset_version,
        "provider": summary.provider,
        "model": summary.model,
        "prompt_version": summary.prompt_version,
        "total_cases": summary.total_cases,
        "passed_cases": summary.passed_cases,
        "failed_cases": summary.failed_cases,
        "errored_cases": summary.errored_cases,
        "average_score": summary.average_score,
        "average_latency_ms": summary.average_latency_ms,
        "jsonl_path": str(summary.jsonl_path) if summary.jsonl_path else None,
        "csv_path": str(summary.csv_path) if summary.csv_path else None,
        "persisted_db_path": persisted_db,
    }
    print(json.dumps(concise, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
