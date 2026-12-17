"""Overview dashboard page displaying real persisted KPIs, trends, and recent runs."""

from __future__ import annotations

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
from app.services import load_overview_metrics
from eval_platform.storage import StorageError


def render(db_path: str) -> None:
    """Render persisted platform overview metrics, charts, and recent runs."""
    render_section_header(
        "Platform Overview",
        "Real metrics aggregated directly from persisted SQLite evaluation and adversarial safety runs.",
    )

    try:
        data = load_overview_metrics(db_path=db_path)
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

    st.markdown("---")
    st.subheader("Evaluation Quality Trends & Distribution")
    col_trend, col_dist = st.columns([3, 2])
    with col_trend:
        render_eval_trends_chart(data.eval_trend_rows)
    with col_dist:
        render_pass_fail_chart(
            passed=data.total_passed_examples,
            failed=data.total_failed_examples,
            errored=data.total_error_examples,
        )

    col_ds, col_pm = st.columns(2)
    with col_ds:
        render_dataset_performance_chart(data.dataset_rows)
    with col_pm:
        render_provider_model_chart(data.provider_model_rows)

    st.markdown("---")
    st.subheader("AI Safety Posture (Tracked Separately)")
    if data.safety_category_rows:
        col_chart, col_tbl = st.columns([3, 2])
        with col_chart:
            render_safety_category_chart(data.safety_category_rows)
        with col_tbl:
            st.dataframe(pd.DataFrame(data.safety_category_rows), width="stretch", hide_index=True)
    else:
        st.caption("No persisted safety runs recorded yet.")

    st.markdown("---")
    st.subheader("Recent Runs")
    recent_df = pd.DataFrame(data.recent_runs)
    st.dataframe(recent_df, width="stretch", hide_index=True)

    run_options = [row["run_id"] for row in data.recent_runs]
    if run_options:
        col_sel, col_btn = st.columns([3, 1])
        with col_sel:
            chosen = st.selectbox(
                "Select a recent run to inspect",
                options=run_options,
                key="overview_inspect_run_select",
            )
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Inspect Run", width="stretch"):
                selected_row = next(r for r in data.recent_runs if r["run_id"] == chosen)
                st.session_state["selected_inspect_run_id"] = chosen
                st.session_state["selected_inspect_run_kind"] = selected_row["kind"]
                st.session_state["nav_page"] = "Experiments & History"
                st.rerun()
