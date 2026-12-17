"""Chart builders backed strictly by persisted database records and calibration outputs."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


def render_eval_trends_chart(trend_rows: list[dict[str, Any]]) -> None:
    """Render chronological pass-rate and F1-score trends for persisted evaluation runs."""
    if not trend_rows:
        st.caption("No persisted evaluation runs available for trend charting yet.")
        return

    df = pd.DataFrame(trend_rows)
    df["run_label"] = df["run_id"].str.slice(0, 22)

    melted_cols = ["pass_rate"]
    if df["f1_score"].notna().any():
        melted_cols.append("f1_score")

    long_df = df.melt(
        id_vars=["run_label", "dataset", "provider_model", "started_at"],
        value_vars=melted_cols,
        var_name="metric",
        value_name="value",
    ).dropna(subset=["value"])

    if long_df.empty:
        st.caption("Persisted runs do not have numeric pass-rate or F1 values to plot yet.")
        return

    chart = (
        alt.Chart(long_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("run_label:N", sort=None, title="Evaluation Run (chronological)"),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title="Score / Rate (0–1)"),
            color=alt.Color(
                "metric:N",
                title="Evaluation Metric",
                scale=alt.Scale(range=["#4F8EF7", "#56D364"]),
            ),
            tooltip=["run_label", "dataset", "provider_model", "metric", "value", "started_at"],
        )
        .properties(height=280, title="Evaluation Pass Rate & F1-Score Over Time")
    )
    st.altair_chart(chart, width="stretch")


def render_pass_fail_chart(*, passed: int, failed: int, errored: int) -> None:
    """Render aggregate pass / fail / error distribution across evaluated examples."""
    total = passed + failed + errored
    if total == 0:
        st.caption("No evaluated examples recorded yet.")
        return

    df = pd.DataFrame(
        [
            {"outcome": "Passed", "count": passed},
            {"outcome": "Failed", "count": failed},
            {"outcome": "Errored", "count": errored},
        ]
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
        .encode(
            x=alt.X("outcome:N", title="Outcome"),
            y=alt.Y("count:Q", title="Example Count"),
            color=alt.Color(
                "outcome:N",
                legend=None,
                scale=alt.Scale(
                    domain=["Passed", "Failed", "Errored"],
                    range=["#2EA043", "#F85149", "#D29922"],
                ),
            ),
            tooltip=["outcome", "count"],
        )
        .properties(height=280, title="Evaluation Pass / Fail / Error Distribution")
    )
    st.altair_chart(chart, width="stretch")


def render_dataset_performance_chart(dataset_rows: list[dict[str, Any]]) -> None:
    """Render evaluation pass rate grouped by dataset name."""
    df = pd.DataFrame(dataset_rows)
    if df.empty or df["pass_rate"].isna().all():
        st.caption("No dataset-level evaluation results recorded yet.")
        return
    df = df.dropna(subset=["pass_rate"])
    chart = (
        alt.Chart(df)
        .mark_bar(color="#4F8EF7", cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
        .encode(
            x=alt.X("dataset:N", title="Dataset"),
            y=alt.Y("pass_rate:Q", scale=alt.Scale(domain=[0, 1]), title="Pass Rate"),
            tooltip=["dataset", "runs", "total_examples", "passed", "failed", "pass_rate"],
        )
        .properties(height=260, title="Evaluation Pass Rate by Dataset")
    )
    st.altair_chart(chart, width="stretch")


def render_provider_model_chart(provider_model_rows: list[dict[str, Any]]) -> None:
    """Render evaluation pass rate grouped by provider / model metadata."""
    df = pd.DataFrame(provider_model_rows)
    if df.empty or df["pass_rate"].isna().all():
        st.caption("No provider/model evaluation breakdown available yet.")
        return
    df = df.dropna(subset=["pass_rate"])
    chart = (
        alt.Chart(df)
        .mark_bar(color="#7C8BFF", cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
        .encode(
            x=alt.X("provider_model:N", title="Provider / Model"),
            y=alt.Y("pass_rate:Q", scale=alt.Scale(domain=[0, 1]), title="Pass Rate"),
            tooltip=["provider_model", "runs", "total_examples", "passed", "failed", "pass_rate"],
        )
        .properties(height=260, title="Evaluation Pass Rate by Provider / Model")
    )
    st.altair_chart(chart, width="stretch")


def render_safety_category_chart(safety_rows: list[dict[str, Any]]) -> None:
    """Render safety test outcomes separately grouped by adversarial threat category."""
    if not safety_rows:
        st.caption("No persisted safety runs recorded yet.")
        return
    df = pd.DataFrame(safety_rows)
    if df.empty:
        st.caption("No persisted safety runs recorded yet.")
        return
    if "category" not in df.columns and "group_name" in df.columns:
        df = df.rename(columns={"group_name": "category"})
    melted = df.melt(
        id_vars=["category", "total_cases"],
        value_vars=["passed_cases", "failed_cases"],
        var_name="status",
        value_name="count",
    )
    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusTopLeft=3)
        .encode(
            x=alt.X("category:N", title="Safety Category (Separate from Evaluation Quality)"),
            y=alt.Y("count:Q", title="Test Case Count"),
            color=alt.Color(
                "status:N",
                title="Safety Defense Outcome",
                scale=alt.Scale(
                    domain=["passed_cases", "failed_cases"],
                    range=["#2EA043", "#F85149"],
                ),
            ),
            tooltip=["category", "status", "count", "total_cases"],
        )
        .properties(height=270, title="AI Safety Test Outcomes by Threat Category")
    )
    st.altair_chart(chart, width="stretch")


def render_calibration_comparison_chart(items: list[dict[str, Any]]) -> None:
    """Render human vs. judge average absolute error across comparable dimensions."""
    if not items:
        return
    df = pd.DataFrame(items)
    if df.empty:
        return
    chart = (
        alt.Chart(df)
        .mark_bar(color="#4F8EF7", cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
        .encode(
            x=alt.X("id:N", title="Calibration Example ID"),
            y=alt.Y("max_abs_error:Q", title="Max Absolute Score Error (|Judge - Human|)"),
            tooltip=[
                "id",
                "human_relevance_score",
                "judge_relevance_score",
                "human_groundedness_score",
                "judge_groundedness_score",
                "human_completeness_score",
                "judge_completeness_score",
                "has_significant_disagreement",
            ],
        )
        .properties(height=250, title="Per-Example Judge vs. Human Disagreement (Max |Error|)")
    )
    st.altair_chart(chart, width="stretch")


def render_reliability_diagram(buckets: list[dict[str, Any]]) -> None:
    """Render confidence reliability diagram comparing mean confidence vs empirical accuracy."""
    df = pd.DataFrame(buckets)
    if df.empty or df["count"].sum() == 0:
        st.caption("No valid numeric probability samples available to plot a reliability diagram.")
        return

    non_empty = df[df["count"] > 0].copy()
    bars = (
        alt.Chart(non_empty)
        .mark_bar(color="#4F8EF7", cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
        .encode(
            x=alt.X("bucket_label:N", title="Confidence Bucket"),
            y=alt.Y(
                "empirical_accuracy:Q",
                scale=alt.Scale(domain=[0, 1]),
                title="Empirical Accuracy",
            ),
            tooltip=["bucket_label", "count", "mean_confidence", "empirical_accuracy", "abs_gap"],
        )
    )
    points = (
        alt.Chart(non_empty)
        .mark_point(color="#56D364", size=90, filled=True)
        .encode(
            x=alt.X("bucket_label:N"),
            y=alt.Y("mean_confidence:Q"),
            tooltip=["bucket_label", "mean_confidence", "empirical_accuracy"],
        )
    )
    chart = (bars + points).properties(
        height=260,
        title="Reliability Diagram (Bars = Empirical Accuracy, Green Dots = Mean Confidence)",
    )
    st.altair_chart(chart, width="stretch")
