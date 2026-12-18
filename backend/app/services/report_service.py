"""Service functions integrating persisted report generation, listing, and downloads."""

from __future__ import annotations

from pathlib import Path

from backend.app.config import DEFAULT_REPORTS_DIR, ROOT_DIR, get_storage_service
from eval_platform.storage import StoredReport


def list_exportable_runs(db_path: str | Path | None = None) -> list[tuple[str, str]]:
    """Return (run_id, label) pairs for all persisted evaluation and safety runs."""
    storage = get_storage_service(db_path=db_path)
    items: list[tuple[str, str]] = []
    for run in storage.runs.list_runs(limit=200):
        items.append(
            (
                run.run_id,
                f"{run.run_id} ({run.run_type.value} | {run.dataset_name or 'N/A'} | {run.model or 'N/A'})",
            )
        )
    for srun in storage.safety_runs.list_safety_runs(limit=200):
        items.append(
            (
                srun.safety_run_id,
                f"{srun.safety_run_id} (safety_eval | {srun.dataset_name} | {srun.model})",
            )
        )
    return items


def list_stored_reports(
    *,
    run_id: str | None = None,
    report_type: str | None = None,
    limit: int = 100,
    db_path: str | Path | None = None,
) -> list[StoredReport]:
    """List persisted report metadata rows ordered newest-first."""
    storage = get_storage_service(db_path=db_path)
    return storage.reports.list_reports(
        run_id=run_id or None,
        report_type=report_type or None,
        limit=limit,
    )


def export_reports_for_run(
    run_id: str,
    *,
    output_dir: str | Path = DEFAULT_REPORTS_DIR / "dashboard",
    formats: tuple[str, ...] = ("json", "csv", "markdown"),
    overwrite: bool = False,
    prefix: str | None = None,
    db_path: str | Path | None = None,
) -> list[StoredReport]:
    """Generate and persist JSON, CSV, and Markdown reports via StorageService."""
    storage = get_storage_service(db_path=db_path)
    return storage.generate_reports(
        run_id,
        output_dir,
        formats=formats,
        overwrite=overwrite,
        prefix=prefix,
    )


def read_report_content(report: StoredReport) -> tuple[str | None, str | None]:
    """Safely read stored or file-backed report content for preview and download."""
    if report.content is not None:
        return report.content, None
    if not report.file_path:
        return None, "Report has neither inline content nor a file path."

    candidate = Path(report.file_path)
    if not candidate.is_absolute():
        candidate = ROOT_DIR / candidate

    if not candidate.exists() or not candidate.is_file():
        return None, f"Report file no longer exists on disk: {candidate}"

    try:
        return candidate.read_text(encoding="utf-8"), None
    except OSError as exc:
        return None, f"Unable to read report file: {exc}"
