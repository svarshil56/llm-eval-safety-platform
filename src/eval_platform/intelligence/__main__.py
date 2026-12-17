"""CLI entry point for the Evaluation Intelligence Engine."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from eval_platform.config import get_settings
from eval_platform.datasets import load_dataset
from eval_platform.evaluation.runner import DefaultEvalApplication
from eval_platform.intelligence import (
    MetamorphicTransformType,
    RegressionThresholds,
    analyze_failures,
    analyze_persisted_run_confidence,
    run_metamorphic_suite,
    run_regression_analysis,
)
from eval_platform.providers import ProviderError
from eval_platform.storage import StorageError, StorageService


def main(argv: list[str] | None = None) -> int:
    """Run regression analysis, failure intelligence, metamorphic testing, or calibration."""
    parser = argparse.ArgumentParser(
        prog="python -m eval_platform.intelligence",
        description="Evaluation Intelligence Engine CLI.",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite DB path override.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    reg = subparsers.add_parser("regression", help="Run automated regression analysis on two runs.")
    reg.add_argument("--baseline", required=True, help="Baseline run ID.")
    reg.add_argument("--candidate", required=True, help="Candidate run ID.")
    reg.add_argument("--max-pass-drop", type=float, default=0.05)
    reg.add_argument("--max-new-failures", type=int, default=0)

    fail = subparsers.add_parser("failures", help="Classify and group failures across persisted runs.")
    fail.add_argument("--run-id", nargs="*", default=None, help="Run IDs to analyze.")

    meta = subparsers.add_parser("metamorphic", help="Run metamorphic robustness perturbations.")
    meta.add_argument("--dataset", default="data/datasets/sample_eval.jsonl")
    meta.add_argument("--max-cases", type=int, default=3)

    conf = subparsers.add_parser("confidence", help="Compute confidence calibration for a persisted run.")
    conf.add_argument("--run-id", required=True, help="Persisted run ID.")

    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))

    try:
        storage = StorageService.from_settings(settings, db_path=args.db_path)

        if args.command == "regression":
            thresholds = RegressionThresholds(
                max_pass_rate_drop=args.max_pass_drop,
                max_new_failures=args.max_new_failures,
            )
            rep = run_regression_analysis(
                storage, args.baseline, args.candidate, thresholds=thresholds
            )
            print(rep.model_dump_json(indent=2))
            return 0 if rep.decision.value != "FAIL" else 2

        if args.command == "failures":
            rep = analyze_failures(storage, run_ids=args.run_id or None)
            print(rep.model_dump_json(indent=2))
            return 0

        if args.command == "metamorphic":
            ds = load_dataset(args.dataset)
            app = DefaultEvalApplication.from_settings(settings)
            rep = run_metamorphic_suite(
                ds.cases[: max(1, args.max_cases)],
                app=app,
                transforms=[
                    MetamorphicTransformType.PARAPHRASE,
                    MetamorphicTransformType.MINOR_TYPO,
                    MetamorphicTransformType.WHITESPACE_FORMATTING,
                ],
            )
            print(rep.model_dump_json(indent=2))
            return 0

        rep = analyze_persisted_run_confidence(storage, args.run_id)
        print(rep.model_dump_json(indent=2))
        return 0
    except (StorageError, ProviderError, FileNotFoundError, ValueError) as exc:
        print(f"Intelligence command failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
