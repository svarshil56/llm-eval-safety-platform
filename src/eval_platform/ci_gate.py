"""CI regression gate CLI outputting structured Markdown summaries and deterministic exit codes."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from eval_platform.config import get_settings
from eval_platform.evaluation.runner import EvaluationRunner
from eval_platform.intelligence.regression import (
    RegressionDecision,
    RegressionReport,
    RegressionThresholds,
    run_regression_analysis,
)
from eval_platform.storage import StorageError, StorageService


def format_regression_markdown(report: RegressionReport) -> str:
    """Render a concise GitHub PR comment Markdown summary from a RegressionReport."""
    badge = {
        RegressionDecision.PASS: "PASS",
        RegressionDecision.REVIEW: "REVIEW",
        RegressionDecision.FAIL: "FAIL",
    }[report.decision]

    def _fmt_pct_delta(val: float | None) -> str:
        if val is None:
            return "N/A"
        sign = "+" if val > 0 else ""
        return f"{sign}{val * 100:.2f}%"

    def _fmt_ms_delta(val: float | None) -> str:
        if val is None:
            return "N/A"
        sign = "+" if val > 0 else ""
        return f"{sign}{val:.2f} ms"

    lines = [
        f"## AI Eval Studio — Regression Gate: **{badge}**",
        "",
        f"- **Baseline Run:** `{report.baseline_run_id}`",
        f"- **Candidate Run:** `{report.candidate_run_id}`",
        f"- **Comparison Type:** `{report.comparison_type}` · **Matched Cases:** `{report.matched_case_count}`",
        "",
        "| Metric | Delta (Candidate - Baseline) |",
        "| --- | --- |",
        f"| Pass Rate | `{_fmt_pct_delta(report.pass_rate_delta)}` |",
        f"| Precision | `{_fmt_pct_delta(report.precision_delta)}` |",
        f"| Recall | `{_fmt_pct_delta(report.recall_delta)}` |",
        f"| F1-Score | `{_fmt_pct_delta(report.f1_delta)}` |",
        f"| Mean Latency | `{_fmt_ms_delta(report.mean_latency_delta_ms)}` |",
        f"| Newly Failing Cases | `{len(report.newly_failing_ids)}` |",
        f"| Fixed Cases | `{len(report.fixed_ids)}` |",
        f"| McNemar Significance | `{'N/A' if not report.significance or report.significance.p_value is None else f'p={report.significance.p_value:.4f} ({report.significance.significant})'}` |",
        "",
    ]

    if report.decision_reasons:
        lines.append("### Gate Findings")
        for reason in report.decision_reasons:
            lines.append(f"- {reason}")
        lines.append("")

    if report.newly_failing_ids:
        lines.append(f"**Newly failing IDs:** `{', '.join(report.newly_failing_ids)}`")
        lines.append("")

    if report.compatibility_warnings:
        lines.append("### Compatibility Warnings")
        for warn in report.compatibility_warnings:
            lines.append(f"- {warn}")
        lines.append("")

    lines.append(f"_{report.statistical_note}_")
    return "\n".join(lines) + "\n"


def _persist_eval_run(
    storage: StorageService,
    dataset_path: str | Path,
    *,
    run_id: str,
    prompt_version: str,
) -> None:
    settings = get_settings().model_copy(
        update={
            "provider_mode": "mock",
            "llm_provider": "mock",
            "llm_mock_mode": True,
            "prompt_version": prompt_version,
        }
    )
    runner = EvaluationRunner.from_settings(settings)
    summary = runner.run(dataset_path, save_results=False, run_id=run_id)
    storage.persist_evaluation_run(summary)


def main(argv: list[str] | None = None) -> int:
    """Execute regression gate on two persisted run IDs or synthetic datasets in mock mode.

    Exit codes:
      0 — PASS (or REVIEW when --fail-on-review is not set)
      1 — Operational/validation error, or REVIEW when --fail-on-review is set
      2 — Regression FAIL (gate breached thresholds)
    """
    parser = argparse.ArgumentParser(
        prog="python -m eval_platform.ci_gate",
        description="CI/CD regression gate exiting non-zero on regression FAIL.",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite DB path.")
    parser.add_argument("--baseline-run", default=None, help="Existing baseline run ID in SQLite.")
    parser.add_argument("--candidate-run", default=None, help="Existing candidate run ID in SQLite.")
    parser.add_argument(
        "--dataset",
        default="data/datasets/phase5_eval.jsonl",
        help="Candidate dataset when running standalone mock evaluation in CI.",
    )
    parser.add_argument(
        "--baseline-dataset",
        default=None,
        help="Optional baseline dataset (defaults to --dataset in standalone CI mock mode).",
    )
    parser.add_argument("--max-pass-drop", type=float, default=0.05)
    parser.add_argument("--max-f1-drop", type=float, default=0.05)
    parser.add_argument("--max-new-failures", type=int, default=0)
    parser.add_argument(
        "--fail-on-review",
        action="store_true",
        help="Exit non-zero (1) if the regression decision is REVIEW.",
    )
    parser.add_argument(
        "--require-significance",
        action="store_true",
        help="Require McNemar p < 0.05 before threshold breaches emit FAIL (otherwise REVIEW).",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON report.")
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="Optional path to write GitHub PR Markdown summary.",
    )

    args = parser.parse_args(argv)
    thresholds = RegressionThresholds(
        max_pass_rate_drop=args.max_pass_drop,
        max_f1_drop=args.max_f1_drop,
        max_new_failures=args.max_new_failures,
        require_statistical_significance=args.require_significance,
    )

    try:
        settings = get_settings()
        if args.baseline_run and args.candidate_run:
            storage = StorageService.from_settings(settings, db_path=args.db_path)
            report = run_regression_analysis(
                storage,
                args.baseline_run,
                args.candidate_run,
                thresholds=thresholds,
            )
        elif args.baseline_run or args.candidate_run:
            print(
                "Error: provide both --baseline-run and --candidate-run together.",
                file=sys.stderr,
            )
            return 1
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_db = Path(tmpdir) / "ci_gate.sqlite3"
                storage = StorageService.from_settings(settings, db_path=args.db_path or tmp_db)
                baseline_ds = args.baseline_dataset or args.dataset
                _persist_eval_run(
                    storage, baseline_ds, run_id="ci-baseline-mock", prompt_version="v1"
                )
                _persist_eval_run(
                    storage, args.dataset, run_id="ci-candidate-mock", prompt_version="v1"
                )
                report = run_regression_analysis(
                    storage,
                    "ci-baseline-mock",
                    "ci-candidate-mock",
                    thresholds=thresholds,
                )
    except (StorageError, FileNotFoundError, ValueError) as exc:
        print(f"CI gate execution failed: {exc}", file=sys.stderr)
        return 1

    md_text = format_regression_markdown(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        md_p = Path(args.markdown_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md_text, encoding="utf-8")

    print(md_text)

    if report.decision == RegressionDecision.FAIL:
        return 2
    if report.decision == RegressionDecision.REVIEW and args.fail_on_review:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
