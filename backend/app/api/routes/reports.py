"""Report generation, browsing, preview, and file download endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from backend.app.config import DEFAULT_REPORTS_DIR
from backend.app.services import (
    export_reports_for_run,
    list_stored_reports,
    read_report_content,
)
from backend.app.api.dependencies import get_api_storage
from backend.app.schemas import ReportExportRequest

router = APIRouter(prefix="/api/reports", tags=["reports"])

_MEDIA_TYPES = {
    "json": "application/json; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
    "markdown": "text/markdown; charset=utf-8",
}

_EXT = {"json": "json", "csv": "csv", "markdown": "md"}


@router.get("")
def list_reports(
    run_id: str | None = Query(default=None),
    report_type: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db_path: str | None = Query(default=None),
):
    """List persisted JSON, CSV, and Markdown report metadata rows."""
    reports = list_stored_reports(
        run_id=run_id, report_type=report_type, limit=limit, db_path=db_path
    )
    items = []
    for r in reports:
        data = r.model_dump(mode="json")
        data["file_exists"] = bool(r.file_path and Path(r.file_path).exists())
        items.append(data)
    return {"reports": items}


@router.post("/export", status_code=201)
def export_reports(
    payload: ReportExportRequest, db_path: str | None = Query(default=None)
):
    """Generate and persist JSON/CSV/Markdown reports for a historical run."""
    if not payload.formats:
        raise HTTPException(status_code=422, detail="At least one format is required.")
    created = export_reports_for_run(
        payload.run_id,
        output_dir=DEFAULT_REPORTS_DIR / "dashboard",
        formats=tuple(payload.formats),
        overwrite=payload.overwrite,
        prefix=(payload.prefix or "").strip() or None,
        db_path=db_path,
    )
    return {"reports": [r.model_dump(mode="json") for r in created]}


@router.get("/{report_id}")
def get_report(report_id: str, db_path: str | None = Query(default=None)):
    """Retrieve stored report metadata along with readable content."""
    storage = get_api_storage(db_path=db_path)
    report = storage.reports.get_report(report_id)
    content, err = read_report_content(report)
    return {
        "report": report.model_dump(mode="json"),
        "content": content,
        "read_error": err,
    }


@router.get("/{report_id}/download")
def download_report(report_id: str, db_path: str | None = Query(default=None)):
    """Download a persisted report as JSON, CSV, or Markdown."""
    storage = get_api_storage(db_path=db_path)
    report = storage.reports.get_report(report_id)
    content, err = read_report_content(report)
    if content is None:
        raise HTTPException(status_code=404, detail=err or "Report content unavailable.")
    ext = _EXT.get(report.format, "txt")
    media_type = _MEDIA_TYPES.get(report.format, "text/plain; charset=utf-8")
    filename = f"{report.run_id}_{report.report_id}.{ext}"
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
