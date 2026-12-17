"""Reports generation, preview, and JSON/CSV/Markdown download page."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.components import render_empty_state, render_section_header
from app.services import (
    export_reports_for_run,
    list_exportable_runs,
    list_stored_reports,
    read_report_content,
)
from eval_platform.storage import RecordNotFoundError, ReportPathError, StorageError


def render(db_path: str) -> None:
    """Render report generation controls, persisted report browser, preview, and downloads."""
    render_section_header(
        "Reports & Downloads",
        "Generate JSON, CSV, and Markdown reports from persisted runs using existing backend exporters, preview contents, and download files.",
    )

    _render_generate_section(db_path)
    st.markdown("---")
    _render_browse_and_download_section(db_path)


def _render_generate_section(db_path: str) -> None:
    st.subheader("Generate Reports from Persisted Run")
    try:
        exportable = list_exportable_runs(db_path=db_path)
    except StorageError as exc:
        st.error(f"Unable to query persisted runs: {exc}")
        return

    if not exportable:
        render_empty_state(
            "No persisted runs available to export",
            "Run an evaluation or safety suite with SQLite persistence enabled first.",
        )
        return

    label_by_id = dict(exportable)
    run_ids = [rid for rid, _ in exportable]

    with st.form("generate_reports_form"):
        col1, col2 = st.columns(2)
        with col1:
            selected_run_id = st.selectbox(
                "Persisted Run",
                options=run_ids,
                format_func=lambda rid: label_by_id[rid],
            )
            formats = st.multiselect(
                "Formats",
                options=["json", "csv", "markdown"],
                default=["json", "csv", "markdown"],
            )
        with col2:
            output_dir = st.text_input("Output Directory", value="reports/dashboard")
            prefix = st.text_input(
                "Filename Prefix (optional, defaults to run ID)",
                value="",
            )
            overwrite = st.checkbox("Overwrite existing report files", value=True)

        submitted = st.form_submit_button("Generate Reports", type="primary")

    if submitted:
        if not formats:
            st.error("Select at least one output format (json, csv, or markdown).")
            return
        with st.spinner("Generating reports via backend exporters..."):
            try:
                created = export_reports_for_run(
                    selected_run_id,
                    output_dir=output_dir,
                    formats=tuple(formats),
                    overwrite=overwrite,
                    prefix=prefix.strip() or None,
                    db_path=db_path,
                )
                st.success(
                    f"Generated {len(created)} report file(s) for `{selected_run_id}`."
                )
            except (RecordNotFoundError, ReportPathError, StorageError, ValueError) as exc:
                st.error(f"Report generation failed: {exc}")


def _render_browse_and_download_section(db_path: str) -> None:
    st.subheader("Browse, Preview & Download Reports")
    try:
        reports = list_stored_reports(limit=200, db_path=db_path)
    except StorageError as exc:
        st.error(f"Unable to load stored reports: {exc}")
        return

    if not reports:
        render_empty_state(
            "No persisted reports registered yet",
            "Use the generator above (or `python -m eval_platform.storage reports export`) to create reports.",
        )
        return

    report_types = ["All"] + sorted({r.report_type for r in reports})
    selected_type = st.selectbox("Filter Report Type", options=report_types)
    filtered = [
        r for r in reports if selected_type == "All" or r.report_type == selected_type
    ]
    if not filtered:
        st.info("No reports match that filter.")
        return

    df = pd.DataFrame(
        [
            {
                "report_id": r.report_id,
                "run_id": r.run_id,
                "report_type": r.report_type,
                "format": r.format,
                "file_path": r.file_path or "<inline>",
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
            for r in filtered
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)

    rep_map = {
        r.report_id: f"{r.report_id} ({r.format.upper()} | {r.run_id})"
        for r in filtered
    }
    chosen_id = st.selectbox(
        "Select Report to Preview & Download",
        options=list(rep_map.keys()),
        format_func=lambda rid: rep_map[rid],
    )
    chosen = next(r for r in filtered if r.report_id == chosen_id)

    content, err = read_report_content(chosen)
    if err is not None or content is None:
        st.error(err or "Report content unavailable.")
        return

    mime_map = {
        "json": "application/json",
        "csv": "text/csv",
        "markdown": "text/markdown",
        "md": "text/markdown",
    }
    ext_map = {"json": "json", "csv": "csv", "markdown": "md", "md": "md"}
    fmt = chosen.format.lower()
    download_name = (
        Path(chosen.file_path).name
        if chosen.file_path
        else f"{chosen.run_id}.{ext_map.get(fmt, 'txt')}"
    )

    st.download_button(
        label=f"Download {fmt.upper()} Report ({download_name})",
        data=content,
        file_name=download_name,
        mime=mime_map.get(fmt, "text/plain"),
        type="primary",
    )

    with st.expander("Report Preview", expanded=True):
        if fmt == "json":
            try:
                st.json(json.loads(content))
            except json.JSONDecodeError:
                st.code(content, language="json")
        elif fmt in {"markdown", "md"}:
            st.markdown(content)
        else:
            st.code(content, language="text")
