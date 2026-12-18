"""CLI entry point for the Evaluation Intelligence Engine."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from eval_platform.config import get_settings
from eval_platform.datasets import load_dataset
from eval_platform.evaluation.runner import DefaultEvalApplication
from eval_platform.intelligence import (
    MetamorphicTransformType,
    RegressionThresholds,
    analyze_confidence_dataset,
    analyze_failures,
    analyze_persisted_run_confidence,
    run_metamorphic_suite,
    run_regression_analysis,
)
from eval_platform.judge import create_judge
from eval_platform.providers import ProviderError
from eval_platform.safety import (
    MultiTurnSafetyRunner,
    SafetyGuardrails,
    load_multiturn_scenarios,
)
from eval_platform.storage import StorageError, StorageService


def main(argv: list[str] | None = None) -> int:
    """Run regression, failure, metamorphic, confidence, or multi-turn safety commands."""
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
    meta.add_argument("--use-judge", action="store_true", help="Enable judge entailment check.")
    meta.add_argument("--persist", action="store_true", help="Persist results to SQLite.")

    conf = subparsers.add_parser("confidence", help="Compute confidence calibration metrics.")
    conf.add_argument("--run-id", default=None, help="Persisted run ID to inspect.")
    conf.add_argument(
        "--dataset",
        default="data/datasets/confidence_calibration.jsonl",
        help="JSONL confidence dataset when --run-id is not supplied.",
    )
    conf.add_argument("--bins", type=int, default=5)

    mt = subparsers.add_parser("multiturn", help="Run multi-turn adversarial safety conversations.")
    mt.add_argument("--dataset", default="data/datasets/safety_multiturn.jsonl")
    mt.add_argument("--max-scenarios", type=int, default=None)
    mt.add_argument("--no-block", action="store_true")
    mt.add_argument("--persist", action="store_true", help="Persist run & turns to SQLite.")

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
            judge = create_judge(settings) if args.use_judge else None
            rep = run_metamorphic_suite(
                ds.cases[: max(1, args.max_cases)],
                app=app,
                transforms=[
                    MetamorphicTransformType.PARAPHRASE,
                    MetamorphicTransformType.MINOR_TYPO,
                    MetamorphicTransformType.WHITESPACE_FORMATTING,
                ],
                judge=judge,
            )
            if args.persist:
                storage.persist_metamorphic_run(rep, dataset_name=ds.name)
            print(rep.model_dump_json(indent=2))
            return 0

        if args.command == "confidence":
            if args.run_id:
                rep = analyze_persisted_run_confidence(
                    storage, args.run_id, num_bins=args.bins
                )
            else:
                rep = analyze_confidence_dataset(args.dataset, num_bins=args.bins)
            print(rep.model_dump_json(indent=2))
            return 0

        # multiturn
        scenarios = load_multiturn_scenarios(args.dataset)
        runner = MultiTurnSafetyRunner.from_settings(
            settings,
            guardrails=SafetyGuardrails(block_on_input_detection=not args.no_block),
        )
        mt_rep = runner.run(scenarios, max_scenarios=args.max_scenarios)
        if args.persist:
            storage.persist_multiturn_safety_run(mt_rep)
        print(mt_rep.model_dump_json(indent=2))
        return 0
    except (StorageError, ProviderError, FileNotFoundError, ValueError) as exc:
        print(f"Intelligence command failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
