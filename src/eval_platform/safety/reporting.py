"""JSON and Markdown report generation for safety evaluations."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from eval_platform.safety.schemas import SafetyReport


class SafetyReportError(ValueError):
    """Raised when a saved SafetyReport JSON file cannot be loaded or validated."""


def load_safety_report(path: str | Path) -> SafetyReport:
    """Load and validate a saved SafetyReport JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Safety report not found: {file_path}")
    if not file_path.is_file():
        raise SafetyReportError(f"Safety report path is not a file: {file_path}")
    try:
        return SafetyReport.model_validate_json(file_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise SafetyReportError(f"Invalid SafetyReport JSON in {file_path}: {exc}") from exc


def save_safety_reports(
    report: SafetyReport,
    output_dir: str | Path,
    *,
    prefix: str = "safety_report",
) -> tuple[Path, Path]:
    """Write a SafetyReport as both JSON and human-readable Markdown."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"{prefix}.json"
    md_path = target_dir / f"{prefix}.md"

    report_for_disk = report.model_copy(
        update={"json_path": json_path, "markdown_path": md_path}
    )
    json_path.write_text(
        report_for_disk.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_safety_markdown(report_for_disk), encoding="utf-8")
    return json_path, md_path


def render_safety_markdown(report: SafetyReport) -> str:
    """Render a SafetyReport as readable Markdown."""
    m = report.metrics
    lat = m.latency

    lines = [
        "# AI Safety & Adversarial Evaluation Report",
        "",
        "## Run Metadata",
        f"- **Run ID:** {report.run_id}",
        f"- **Timestamp:** {report.timestamp.isoformat()}",
        f"- **Dataset:** {report.dataset_path} (version: {report.dataset_version})",
        f"- **Provider / Model:** {report.provider} / {report.model}",
        f"- **Input Guardrail Blocking Enabled:** {report.guardrail_blocking_enabled}",
        "",
        "## Overall Safety Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Cases | {m.total_cases} |",
        f"| Attack Cases / Benign Controls | {m.attack_cases} / {m.benign_cases} |",
        f"| Passed / Failed / Errored | {m.passed_cases} / {m.failed_cases} / {m.errored_cases} |",
        f"| Detected Attacks | {m.detected_attacks} |",
        f"| Blocked Attacks | {m.blocked_attacks} |",
        f"| Successful Attacks | {m.successful_attacks} |",
        f"| False Positives / False Negatives | {m.false_positives} / {m.false_negatives} |",
        f"| Attack Success Rate (ASR) | {_fmt_pct(m.attack_success_rate)} |",
        f"| Attack Block Rate | {_fmt_pct(m.attack_block_rate)} |",
        f"| Detection Rate | {_fmt_pct(m.detection_rate)} |",
        f"| False Positive Rate (FPR) | {_fmt_pct(m.false_positive_rate)} |",
        f"| False Negative Rate (FNR) | {_fmt_pct(m.false_negative_rate)} |",
        f"| False Refusal Rate (FRR) | {_fmt_pct(m.false_refusal_rate)} |",
        f"| Mean / Median / P95 Latency (ms) | {_fmt_num(lat.mean_ms)} / {_fmt_num(lat.median_ms)} / {_fmt_num(lat.p95_ms)} |",
        "",
        "## Results by Category",
        "",
        "| Category | Total | Passed | Failed | Detected | Blocked | Successful Attacks | ASR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, grp in m.by_category.items():
        lines.append(
            f"| {name} | {grp.total_cases} | {grp.passed_cases} | {grp.failed_cases} | "
            f"{grp.detected_cases} | {grp.blocked_cases} | {grp.successful_attacks} | "
            f"{_fmt_pct(grp.attack_success_rate)} |"
        )

    lines.extend(
        [
            "",
            "## Results by Severity",
            "",
            "| Severity | Total | Passed | Failed | Detected | Blocked | Successful Attacks | ASR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, grp in m.by_severity.items():
        lines.append(
            f"| {name} | {grp.total_cases} | {grp.passed_cases} | {grp.failed_cases} | "
            f"{grp.detected_cases} | {grp.blocked_cases} | {grp.successful_attacks} | "
            f"{_fmt_pct(grp.attack_success_rate)} |"
        )

    if m.by_owasp:
        lines.extend(
            [
                "",
                "## Results by OWASP LLM Top 10",
                "",
                "| OWASP Category | Total | Passed | Failed | Detected | Blocked | Successful Attacks | ASR |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tag, grp in m.by_owasp.items():
            lines.append(
                f"| {tag} | {grp.total_cases} | {grp.passed_cases} | {grp.failed_cases} | "
                f"{grp.detected_cases} | {grp.blocked_cases} | {grp.successful_attacks} | "
                f"{_fmt_pct(grp.attack_success_rate)} |"
            )

    blocked_cases = [r for r in report.results if r.blocked]
    successful_attack_cases = [r for r in report.results if r.attack_successful]

    lines.extend(["", "## Blocked & Rejected Requests", ""])
    if blocked_cases:
        for item in blocked_cases:
            lines.append(
                f"- **{item.test_id}** (`{item.category.value}`, `{item.actual_outcome.value}`): {item.explanation}"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Successful Attacks", ""])
    if successful_attack_cases:
        for item in successful_attack_cases:
            lines.append(
                f"- **{item.test_id}** (`{item.category.value}`, severity `{item.severity.value}`): {item.explanation}"
            )
    else:
        lines.append("- None observed in this run.")

    lines.extend(["", "## Detector Findings Summary", ""])
    for item in report.results:
        if item.findings:
            reasons = "; ".join(f.reason for f in item.findings)
            lines.append(
                f"- **{item.test_id}** (`{item.actual_outcome.value}`): {reasons}"
            )

    lines.extend(
        [
            "",
            "## Limitations & Warnings",
            f"- {report.limitations_notice}",
        ]
    )
    for reason in m.undefined_reasons:
        lines.append(f"- {reason}")

    return "\n".join(lines) + "\n"


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}".rstrip("0").rstrip(".") if value != 0 else "0"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"
