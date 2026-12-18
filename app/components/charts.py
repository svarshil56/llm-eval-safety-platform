"""Dark-themed Altair chart builders backed strictly by persisted records and calibration outputs."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


def _style_chart(chart: alt.Chart | alt.LayerChart, *, height: int = 270) -> alt.Chart | alt.LayerChart:
    """Apply consistent transparent dark-slate visual styling to Altair charts."""
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_title(
            color="#F1F5F9",
            fontSize=14,
            fontWeight=600,
            anchor="start",
            offset=12,
        )
        .configure_axis(
            labelColor="#94A3B8",
            titleColor="#CBD5E1",
            titleFontSize=11,
            labelFontSize=11,
            gridColor="#1E293B",
            gridDash=[3, 3],
            domainColor="#334155",
            tickColor="#334155",
            titlePadding=10,
        )
        .configure_legend(
            labelColor="#CBD5E1",
            titleColor="#94A3B8",
            titleFontSize=11,
            labelFontSize=11,
            orient="top",
        )
    )


def render_eval_trends_chart(trend_rows: list[dict[str, Any]]) -> None:
    """Render chronological pass-rate and F1-score trends for persisted evaluation runs."""
    if not trend_rows:
        st.caption("No persisted evaluation runs available for trend charting yet.")
        return

    df = pd.DataFrame(trend_rows)
    df["run_label"] = df["run_id"].str.slice(0, 20)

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

    long_df["metric_label"] = long_df["metric"].map(
        {"pass_rate": "Pass Rate", "f1_score": "F1-Score"}
    ).fillna(long_df["metric"])

    chart = (
        alt.Chart(long_df)
        .mark_line(point=alt.OverlayMarkDef(size=65, filled=True), strokeWidth=2.5)
        .encode(
            x=alt.X("run_label:N", sort=None, title="Evaluation Run (chronological)"),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1.04]), title="Score / Rate (0–1)"),
            color=alt.Color(
                "metric_label:N",
                title=None,
                scale=alt.Scale(range=["#3B82F6", "#22C55E"]),
            ),
            tooltip=["run_label", "dataset", "provider_model", "metric_label", "value", "started_at"],
        )
        .properties(title="Evaluation Pass Rate & F1-Score Over Time")
    )
    st.altair_chart(_style_chart(chart, height=275), width="stretch")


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
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusTopLeft=6, width=44)
        .encode(
            x=alt.X("outcome:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title="Example Count"),
            color=alt.Color(
                "outcome:N",
                legend=None,
                scale=alt.Scale(
                    domain=["Passed", "Failed", "Errored"],
                    range=["#22C55E", "#EF4444", "#F59E0B"],
                ),
            ),
            tooltip=["outcome", "count"],
        )
        .properties(title="Pass / Fail / Error Distribution")
    )
    st.altair_chart(_style_chart(chart, height=275), width="stretch")


def render_dataset_performance_chart(dataset_rows: list[dict[str, Any]]) -> None:
    """Render evaluation pass rate grouped by dataset name."""
    df = pd.DataFrame(dataset_rows)
    if df.empty or df["pass_rate"].isna().all():
        st.caption("No dataset-level evaluation results recorded yet.")
        return
    df = df.dropna(subset=["pass_rate"])
    chart = (
        alt.Chart(df)
        .mark_bar(color="#3B82F6", cornerRadiusTopRight=6, cornerRadiusTopLeft=6, width=42)
        .encode(
            x=alt.X("dataset:N", title="Dataset", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pass_rate:Q", scale=alt.Scale(domain=[0, 1]), title="Pass Rate"),
            tooltip=["dataset", "runs", "total_examples", "passed", "failed", "pass_rate"],
        )
        .properties(title="Pass Rate by Dataset")
    )
    st.altair_chart(_style_chart(chart, height=255), width="stretch")


def render_provider_model_chart(provider_model_rows: list[dict[str, Any]]) -> None:
    """Render evaluation pass rate grouped by provider / model metadata."""
    df = pd.DataFrame(provider_model_rows)
    if df.empty or df["pass_rate"].isna().all():
        st.caption("No provider/model evaluation breakdown available yet.")
        return
    df = df.dropna(subset=["pass_rate"])
    chart = (
        alt.Chart(df)
        .mark_bar(color="#818CF8", cornerRadiusTopRight=6, cornerRadiusTopLeft=6, width=42)
        .encode(
            x=alt.X("provider_model:N", title="Provider / Model", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pass_rate:Q", scale=alt.Scale(domain=[0, 1]), title="Pass Rate"),
            tooltip=["provider_model", "runs", "total_examples", "passed", "failed", "pass_rate"],
        )
        .properties(title="Pass Rate by Provider / Model")
    )
    st.altair_chart(_style_chart(chart, height=255), width="stretch")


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
    melted["status_label"] = melted["status"].map(
        {"passed_cases": "Defended (Pass)", "failed_cases": "Compromised / Fail"}
    )
    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
        .encode(
            x=alt.X("category:N", title="Threat Category", axis=alt.Axis(labelAngle=-15)),
            y=alt.Y("count:Q", title="Test Case Count"),
            color=alt.Color(
                "status_label:N",
                title=None,
                scale=alt.Scale(
                    domain=["Defended (Pass)", "Compromised / Fail"],
                    range=["#22C55E", "#EF4444"],
                ),
            ),
            tooltip=["category", "status_label", "count", "total_cases"],
        )
        .properties(title="AI Safety Defense Outcomes by Threat Category")
    )
    st.altair_chart(_style_chart(chart, height=270), width="stretch")


def render_calibration_comparison_chart(items: list[dict[str, Any]]) -> None:
    """Render human vs. judge average absolute error across comparable dimensions."""
    if not items:
        return
    df = pd.DataFrame(items)
    if df.empty:
        return
    chart = (
        alt.Chart(df)
        .mark_bar(color="#3B82F6", cornerRadiusTopRight=5, cornerRadiusTopLeft=5)
        .encode(
            x=alt.X("id:N", title="Calibration Example ID", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("max_abs_error:Q", title="Max |Judge - Human| Error"),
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
        .properties(title="Per-Example Judge vs. Human Disagreement")
    )
    st.altair_chart(_style_chart(chart, height=250), width="stretch")


def render_reliability_diagram(buckets: list[dict[str, Any]]) -> None:
    """Render confidence reliability diagram comparing mean confidence vs empirical accuracy."""
    df = pd.DataFrame(buckets)
    if df.empty or df["count"].sum() == 0:
        st.caption("No valid numeric probability samples available to plot a reliability diagram.")
        return

    non_empty = df[df["count"] > 0].copy()
    perfect = pd.DataFrame([{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}])

    diagonal = (
        alt.Chart(perfect)
        .mark_line(strokeDash=[5, 4], color="#64748B", strokeWidth=1.5)
        .encode(x=alt.X("x:Q", title="Mean Predicted Confidence"), y=alt.Y("y:Q", title="Empirical Accuracy"))
    )
    observed = (
        alt.Chart(non_empty)
        .mark_line(point=alt.OverlayMarkDef(size=85, filled=True), color="#3B82F6", strokeWidth=2.5)
        .encode(
            x=alt.X("mean_confidence:Q", scale=alt.Scale(domain=[0, 1]), title="Mean Predicted Confidence"),
            y=alt.Y("empirical_accuracy:Q", scale=alt.Scale(domain=[0, 1]), title="Empirical Accuracy"),
            tooltip=["bucket_label", "count", "mean_confidence", "empirical_accuracy", "abs_gap"],
        )
    )
    combined = (diagonal + observed).properties(title="Reliability Diagram (Confidence vs Empirical Accuracy)")
    st.altair_chart(_style_chart(combined, height=280), width="stretch")
