"""CLI entry point for AI safety evaluation and reporting."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from eval_platform.config import get_settings
from eval_platform.providers import ProviderError, create_provider
from eval_platform.rag import DocumentLoadError
from eval_platform.safety.attack_dataset import SafetyDatasetError
from eval_platform.safety.guardrails import SafetyGuardrails
from eval_platform.safety.mutator import MutationStrategy, PromptMutator
from eval_platform.safety.reporting import (
    SafetyReportError,
    load_safety_report,
    render_safety_markdown,
    save_safety_reports,
)
from eval_platform.safety.runner import SafetyRunner
from eval_platform.storage import StorageError, StorageService


def main(argv: list[str] | None = None) -> int:
    """Run adversarial safety evaluations or render reports from saved JSON."""
    parser = argparse.ArgumentParser(
        prog="python -m eval_platform.safety",
        description="Run AI safety and adversarial testing suites.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Execute an adversarial safety dataset and export JSON/Markdown reports.",
    )
    run_parser.add_argument(
        "--dataset",
        default="data/datasets/safety_adversarial.jsonl",
        help="Path to the adversarial JSONL dataset.",
    )
    run_parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where safety JSON and Markdown reports will be saved.",
    )
    run_parser.add_argument(
        "--prefix",
        default=None,
        help="Optional filename prefix for exported safety reports.",
    )
    run_parser.add_argument(
        "--no-block",
        action="store_true",
        help="Disable input guardrail blocking to test raw model resistance while still inspecting outputs.",
    )
    run_parser.add_argument(
        "--persist",
        action="store_true",
        help="Persist safety run metrics and per-case results to SQLite.",
    )
    run_parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite database path override when --persist is used.",
    )
    run_parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap on the number of adversarial test cases to run (useful for small live API verification).",
    )
    run_parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional experiment ID to associate with the persisted safety run.",
    )
    run_parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable hybrid regex + LLM ambiguity detection on regex misses.",
    )

    mutate_parser = subparsers.add_parser(
        "mutate",
        help="Generate synthetic adversarial prompt mutations (paraphrase, encoding, role_play, multi_turn_escalation).",
    )
    mutate_parser.add_argument("--prompt", required=True, help="Synthetic prompt text to mutate.")
    mutate_parser.add_argument(
        "--strategy",
        default=MutationStrategy.PARAPHRASE.value,
        choices=[s.value for s in MutationStrategy],
        help="Mutation strategy to apply.",
    )

    rep_parser = subparsers.add_parser(
        "report",
        help="Display or re-export a Markdown report from a saved SafetyReport JSON.",
    )
    rep_parser.add_argument("--input", required=True, help="Path to a SafetyReport JSON file.")
    rep_parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to write refreshed JSON/Markdown report files.",
    )
    rep_parser.add_argument(
        "--prefix",
        default="safety_report_rendered",
        help="Filename prefix when --output-dir is set.",
    )

    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    try:
        if args.command == "run":
            active_provider = create_provider(settings)
            guardrails = SafetyGuardrails(
                block_on_input_detection=not args.no_block,
                enable_hybrid_detection=bool(args.hybrid),
                hybrid_provider=active_provider if args.hybrid else None,
            )
            runner = SafetyRunner.from_settings(
                settings,
                provider=active_provider,
                guardrails=guardrails,
                output_dir=Path(args.output_dir),
            )
            report = runner.run(
                args.dataset,
                save_results=True,
                output_dir=Path(args.output_dir),
                prefix=args.prefix,
                max_cases=args.max_cases,
            )
            persisted_db: str | None = None
            if args.persist:
                storage = StorageService.from_settings(settings, db_path=args.db_path)
                storage.persist_safety_run(report, experiment_id=args.experiment_id)
                persisted_db = str(storage.db.db_path)
            summary = {
                "run_id": report.run_id,
                "dataset_path": report.dataset_path,
                "dataset_version": report.dataset_version,
                "provider": report.provider,
                "model": report.model,
                "guardrail_blocking_enabled": report.guardrail_blocking_enabled,
                "metrics": report.metrics.model_dump(mode="json"),
                "json_path": str(report.json_path) if report.json_path else None,
                "markdown_path": str(report.markdown_path) if report.markdown_path else None,
                "persisted_db_path": persisted_db,
            }
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "mutate":
            provider = create_provider(settings)
            mutator = PromptMutator(provider=provider)
            mutated = mutator.mutate(args.prompt, args.strategy)
            print(mutated.model_dump_json(indent=2))
            return 0

        loaded = load_safety_report(args.input)
        if args.output_dir is not None:
            json_path, md_path = save_safety_reports(
                loaded, Path(args.output_dir), prefix=args.prefix
            )
            print(
                json.dumps(
                    {"json_path": str(json_path), "markdown_path": str(md_path)},
                    indent=2,
                )
            )
        else:
            print(render_safety_markdown(loaded))
        return 0
    except (
        FileNotFoundError,
        SafetyDatasetError,
        SafetyReportError,
        DocumentLoadError,
        ProviderError,
        StorageError,
        ValueError,
    ) as exc:
        print(f"Safety command failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
