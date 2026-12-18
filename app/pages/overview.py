"""Overview dashboard page displaying real persisted KPIs, trends, and recent runs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app.components import (
    render_dataset_performance_chart,
    render_empty_state,
    render_eval_trends_chart,
    render_kpi_row,
    render_pass_fail_chart,
    render_provider_model_chart,
    render_safety_category_chart,
    render_section_header,
)
from app.services import OverviewMetrics, load_overview_metrics
from eval_platform.storage import StorageError


@st.cache_data(show_spinner=False)
def _load_overview_cached(db_path: str, mtime_ns: int, size: int) -> dict:
    """Cache overview metrics per SQLite file mtime/size so UI navigation feels instantaneous."""
    _ = (mtime_ns, size)
    return load_overview_metrics(db_path=db_path).model_dump()


def _get_overview_data(db_path: str) -> OverviewMetrics:
    p = Path(db_path)
    if p.exists():
        stat = p.stat()
        payload = _load_overview_cached(str(p), stat.st_mtime_ns, stat.st_size)
        return OverviewMetrics.model_validate(payload)
    return load_overview_metrics(db_path=db_path)


def render(db_path: str) -> None:
    """Render persisted platform overview metrics, charts, and recent runs."""
    render_section_header(
        "Platform Overview",
        "Real metrics aggregated directly from persisted SQLite evaluation and adversarial safety runs.",
    )

    try:
        data = _get_overview_data(db_path)
    except StorageError as exc:
        st.error(f"Unable to read overview metrics from SQLite: {exc}")
        return

    if data.total_eval_runs == 0 and data.total_safety_runs == 0:
        render_empty_state(
            "No persisted runs found in this SQLite database",
            "Use 'Run Evaluation', 'LLM-as-a-Judge', or 'AI Safety Testing' with SQLite persistence enabled, "
            "or run a CLI workflow with --persist.",
        )
        return

    pass_rate_str = (
        f"{data.overall_pass_rate * 100:.1f}%"
        if data.overall_pass_rate is not None
        else "N/A"
    )
    latency_str = (
        f"{data.mean_eval_latency_ms:.2f} ms"
        if data.mean_eval_latency_ms is not None
        else "N/A"
    )
    latest_str = (
        f"{data.latest_run_status.upper()} ({data.latest_run_type})"
        if data.latest_run_status
        else "N/A"
    )

    render_kpi_row(
        [
            {"label": "Evaluation Runs", "value": data.total_eval_runs},
            {"label": "Evaluated Examples", "value": data.total_evaluated_examples},
            {
                "label": "Overall Eval Pass Rate",
                "value": pass_rate_str,
                "help": "Weighted pass rate across completed evaluation examples (separate from safety metrics).",
            },
            {
                "label": "Avg Eval Latency",
                "value": latency_str,
                "help": "Mean recorded test-run latency across runs with latency metadata.",
            },
            {"label": "Safety Runs", "value": data.total_safety_runs},
            {"label": "Latest Run Status", "value": latest_str},
        ]
    )

    st.subheader("Evaluation Quality Trends & Breakdown")
    col_trend, col_dist = st.columns([3, 2], gap="medium")
    with col_trend:
        with st.container(border=True):
            render_eval_trends_chart(data.eval_trend_rows)
    with col_dist:
        with st.container(border=True):
            render_pass_fail_chart(
                passed=data.total_passed_examples,
                failed=data.total_failed_examples,
                errored=data.total_error_examples,
            )

    col_ds, col_pm = st.columns(2, gap="medium")
    with col_ds:
        with st.container(border=True):
            render_dataset_performance_chart(data.dataset_rows)
    with col_pm:
        with st.container(border=True):
            render_provider_model_chart(data.provider_model_rows)

    st.subheader("AI Safety Posture (Tracked Separately)")
    if data.safety_category_rows:
        col_chart, col_tbl = st.columns([3, 2], gap="medium")
        with col_chart:
            with st.container(border=True):
                render_safety_category_chart(data.safety_category_rows)
        with col_tbl:
            with st.container(border=True):
                st.caption("Threat Category Summary")
                st.dataframe(
                    pd.DataFrame(data.safety_category_rows),
                    width="stretch",
                    hide_index=True,
                )
    else:
        st.caption("No persisted safety runs recorded yet.")

    st.subheader("Recent Runs")
    recent_df = pd.DataFrame(data.recent_runs)
    st.dataframe(
        recent_df,
        width="stretch",
        hide_index=True,
        column_config={
            "run_id": st.column_config.TextColumn("Run ID", width="medium"),
            "kind": st.column_config.TextColumn("Type", width="small"),
            "dataset": st.column_config.TextColumn("Dataset", width="medium"),
            "provider_model": st.column_config.TextColumn("Provider / Model", width="medium"),
            "status": st.column_config.TextColumn("Status", width="small"),
        },
    )

    run_options = [row["run_id"] for row in data.recent_runs]
    if run_options:
        col_sel, col_btn = st.columns([3, 1], vertical_alignment="bottom")
        with col_sel:
            chosen = st.selectbox(
                "Select a recent run to inspect",
                options=run_options,
                key="overview_inspect_run_select",
            )
        with col_btn:
            if st.button("Inspect Run →", width="stretch", type="primary"):
                selected_row = next(r for r in data.recent_runs if r["run_id"] == chosen)
                st.session_state["selected_inspect_run_id"] = chosen
                st.session_state["selected_inspect_run_kind"] = selected_row["kind"]
                st.session_state["nav_page"] = "Experiments & History"
                st.session_state["sidebar_nav_radio"] = "Experiments & History"
                st.rerun()
