"""CLI entry point for LLM-as-a-Judge evaluation and human calibration."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from eval_platform.config import get_settings
from eval_platform.judge.bias import run_judge_bias_suite
from eval_platform.judge.calibration import CalibrationDatasetError, run_calibration
from eval_platform.judge.ensemble import EnsembleJudge
from eval_platform.judge.judge import create_judge
from eval_platform.judge.mock_judge import MockJudge
from eval_platform.judge.schemas import JudgeFailure, JudgeInput, PairwiseJudgeInput
from eval_platform.providers import ProviderError
from eval_platform.storage import StorageError, StorageService


def main(argv: list[str] | None = None) -> int:
    """Run single-example judging or calibration against human-labelled examples."""
    parser = argparse.ArgumentParser(
        prog="python -m eval_platform.judge",
        description="Rubric-based LLM-as-a-Judge evaluation and human calibration CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a single question/answer pair (with optional context).",
    )
    eval_parser.add_argument("--question", required=True, help="Question asked of the model.")
    eval_parser.add_argument("--answer", required=True, help="Model-generated answer to judge.")
    eval_parser.add_argument("--context", default=None, help="Optional retrieved context.")
    eval_parser.add_argument(
        "--reference-answer",
        default=None,
        help="Optional reference answer.",
    )
    eval_parser.add_argument(
        "--output",
        default=None,
        help="Optional path to export the evaluation result JSON.",
    )
    eval_parser.add_argument(
        "--persist",
        action="store_true",
        help="Persist this judge evaluation as a run in SQLite.",
    )
    eval_parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite database path override when --persist is used.",
    )
    eval_parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional experiment ID to associate with the persisted run.",
    )
    eval_parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run name when --persist is used.",
    )

    cal_parser = subparsers.add_parser(
        "calibrate",
        help="Compare judge scores against human-labelled examples.",
    )
    cal_parser.add_argument(
        "--dataset",
        default="data/datasets/judge_calibration.jsonl",
        help="Path to the human-labelled calibration JSONL file.",
    )
    cal_parser.add_argument(
        "--disagreement-threshold",
        type=int,
        default=2,
        help="Absolute score difference threshold flagging significant disagreement.",
    )
    cal_parser.add_argument(
        "--output",
        default=None,
        help="Optional path to export the calibration report JSON.",
    )
    cal_parser.add_argument(
        "--persist",
        action="store_true",
        help="Persist this calibration run and per-example results in SQLite.",
    )
    cal_parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite database path override when --persist is used.",
    )
    cal_parser.add_argument(
        "--experiment-id",
        default=None,
        help="Optional experiment ID to associate with the persisted calibration run.",
    )
    cal_parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run name when --persist is used.",
    )

    pair_parser = subparsers.add_parser(
        "pairwise",
        help="Compare two candidate answers (A vs. B) head-to-head.",
    )
    pair_parser.add_argument("--question", required=True)
    pair_parser.add_argument("--answer-a", required=True)
    pair_parser.add_argument("--answer-b", required=True)
    pair_parser.add_argument("--context", default=None)
    pair_parser.add_argument("--reference-answer", default=None)

    bias_parser = subparsers.add_parser(
        "bias",
        help="Run position, verbosity, and self-preference bias checks on the configured judge.",
    )
    bias_parser.add_argument("--judge-family", default=None)
    bias_parser.add_argument("--output", default=None)

    ens_parser = subparsers.add_parser(
        "ensemble",
        help="Run multi-judge ensemble scoring and flag disagreements.",
    )
    ens_parser.add_argument("--question", required=True)
    ens_parser.add_argument("--answer", required=True)
    ens_parser.add_argument("--context", default=None)
    ens_parser.add_argument("--disagreement-threshold", type=int, default=2)

    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s %(message)s",
    )

    try:
        judge = create_judge(settings)
    except ProviderError as exc:
        print(f"Failed to initialize judge: {exc}", file=sys.stderr)
        return 1

    if args.command == "evaluate":
        try:
            judge_input = JudgeInput(
                question=args.question,
                answer=args.answer,
                context=args.context,
                reference_answer=args.reference_answer,
            )
        except ValueError as exc:
            print(f"Invalid judge input: {exc}", file=sys.stderr)
            return 1

        outcome = judge.evaluate(judge_input)
        if args.persist:
            try:
                storage = StorageService.from_settings(settings, db_path=args.db_path)
                storage.persist_judge_evaluation(
                    judge_input,
                    outcome,
                    run_name=args.run_name,
                    experiment_id=args.experiment_id,
                )
            except StorageError as exc:
                print(f"Failed to persist judge evaluation: {exc}", file=sys.stderr)
                return 1
        payload = outcome.model_dump_json(indent=2)
        if args.output:
            _write_json_file(Path(args.output), payload)
        print(payload)
        return 1 if isinstance(outcome, JudgeFailure) else 0

    if args.command == "pairwise":
        pw_input = PairwiseJudgeInput(
            question=args.question,
            answer_a=args.answer_a,
            answer_b=args.answer_b,
            context=args.context,
            reference_answer=args.reference_answer,
        )
        outcome = judge.evaluate_pairwise(pw_input)
        print(outcome.model_dump_json(indent=2))
        return 1 if isinstance(outcome, JudgeFailure) else 0

    if args.command == "bias":
        bias_rep = run_judge_bias_suite(judge, judge_family=args.judge_family)
        payload = bias_rep.model_dump_json(indent=2)
        if args.output:
            _write_json_file(Path(args.output), payload)
        print(payload)
        return 0

    if args.command == "ensemble":
        judges = [
            judge,
            MockJudge(model_name="mock-judge-strict", strictness_offset=-1)
            if isinstance(judge, MockJudge)
            else create_judge(settings),
        ]
        ens = EnsembleJudge(judges, disagreement_threshold=args.disagreement_threshold)
        ens_res = ens.evaluate(
            JudgeInput(question=args.question, answer=args.answer, context=args.context)
        )
        print(ens_res.model_dump_json(indent=2))
        return 0

    try:
        report = run_calibration(
            args.dataset,
            judge,
            disagreement_threshold=args.disagreement_threshold,
        )
        if args.persist:
            storage = StorageService.from_settings(settings, db_path=args.db_path)
            storage.persist_calibration_report(
                report,
                run_name=args.run_name,
                experiment_id=args.experiment_id,
            )
    except (FileNotFoundError, CalibrationDatasetError, ValueError, StorageError) as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 1

    payload = report.model_dump_json(indent=2)
    if args.output:
        _write_json_file(Path(args.output), payload)
    print(payload)
    return 0


def _write_json_file(output_path: Path, content: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
