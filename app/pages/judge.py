"""LLM-as-a-Judge evaluation and human calibration comparison page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import (
    render_calibration_comparison_chart,
    render_kpi_row,
    render_provider_mode_banner,
    render_section_header,
)
from app.config import build_runtime_settings, discover_dataset_files
from app.services import (
    evaluate_single_judge,
    get_rubric_spec,
    run_judge_calibration_suite,
)
from eval_platform.judge import CalibrationDatasetError, GroundednessStatus, JudgeFailure
from eval_platform.providers import ProviderError
from eval_platform.storage import StorageError


def render(db_path: str) -> None:
    """Render single-answer judging and human calibration comparison tabs."""
    render_section_header(
        "LLM-as-a-Judge & Calibration",
        "Evaluate relevance, groundedness (when context is supplied), and completeness on a 1–5 rubric, and compare against human annotations.",
    )

    base_settings = build_runtime_settings(db_path=db_path)
    rubric = get_rubric_spec()
    with st.expander("View 1–5 Scoring Rubric", expanded=False):
        for dim in (rubric.relevance, rubric.groundedness, rubric.completeness):
            st.markdown(f"**{dim.name}** — {dim.definition}")
            levels_df = pd.DataFrame(
                [
                    {
                        "Score": lvl.score,
                        "Label": lvl.label,
                        "Description": lvl.description,
                    }
                    for lvl in dim.levels.values()
                ]
            )
            st.dataframe(levels_df, width="stretch", hide_index=True)

    tab_single, tab_cal = st.tabs(["Single Answer Judge", "Human Calibration Comparison"])
    with tab_single:
        _render_single_judge_tab(base_settings, db_path)
    with tab_cal:
        _render_calibration_tab(base_settings, db_path)


def _render_single_judge_tab(base_settings, db_path: str) -> None:
    provider_options = ["mock", "openrouter", "openai_compatible"]
    default_mode = base_settings.resolve_provider_mode()

    with st.form("single_judge_form"):
        question = st.text_area(
            "Question",
            value="What does HTTP 201 mean?",
            height=80,
        )
        answer = st.text_area(
            "Model Answer",
            value="HTTP 201 Created means the server fulfilled the request and created one or more new resources.",
            height=90,
        )
        context = st.text_area(
            "Retrieved Context (leave blank to test Groundedness = not_applicable)",
            value="A 201 Created status code indicates that the request has been fulfilled and created a new resource.",
            height=80,
        )
        reference_answer = st.text_input(
            "Optional Reference Answer",
            value="",
        )
        col_m, col_model, col_p = st.columns(3)
        with col_m:
            provider_mode = st.selectbox(
                "Judge Mode",
                options=provider_options,
                index=provider_options.index(default_mode),
                key="judge_single_mode",
            )
        with col_model:
            judge_model_input = st.text_input(
                "Judge Model ID",
                value=base_settings.openrouter_judge_model,
                key="judge_single_model",
                help="Defaults to OPENROUTER_JUDGE_MODEL when OpenRouter is selected.",
            )
        with col_p:
            persist = st.checkbox("Persist judgment to SQLite", value=False)

        submitted = st.form_submit_button("Run Judge Evaluation", type="primary")

    if submitted:
        with st.spinner("Running LLM-as-a-Judge evaluation..."):
            try:
                outcome, stored = evaluate_single_judge(
                    question=question,
                    answer=answer,
                    context=context,
                    reference_answer=reference_answer,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    model_name=judge_model_input if provider_mode != "mock" else None,
                    persist=persist,
                    db_path=db_path,
                )
            except (ValueError, ProviderError, StorageError) as exc:
                st.error(f"Judge input or execution error: {exc}")
                return

        if isinstance(outcome, JudgeFailure):
            st.error(
                f"Judge failed ({outcome.error_category}): {outcome.error_message}"
            )
            return

        render_provider_mode_banner(
            provider=outcome.provider_name or outcome.evaluation_method.value,
            model=outcome.judge_model,
            is_mock=outcome.flags.is_mock,
            extra_label=(
                "Deterministic MockJudge (not a real LLM)"
                if outcome.flags.is_mock
                else f"Live {outcome.evaluation_method.value}"
            )
            + (f" | Saved run {stored.run_id}" if stored else ""),
        )
        groundedness_val = (
            f"{outcome.groundedness_score} / 5"
            if outcome.groundedness_status == GroundednessStatus.APPLICABLE
            and outcome.groundedness_score is not None
            else "N/A (No Context)"
        )
        tokens_str = (
            f"{outcome.usage.prompt_tokens}/{outcome.usage.completion_tokens} ({outcome.usage.total_tokens})"
            if outcome.usage is not None
            else "N/A"
        )
        cost_str = f"${outcome.cost_usd:.6f}" if outcome.cost_usd is not None else "N/A"
        render_kpi_row(
            [
                {"label": "Relevance (1–5)", "value": f"{outcome.relevance_score} / 5"},
                {"label": "Groundedness (1–5)", "value": groundedness_val},
                {"label": "Completeness (1–5)", "value": f"{outcome.completeness_score} / 5"},
                {"label": "Latency", "value": f"{outcome.latency_ms:.3f} ms"},
                {"label": "Tokens (P/C/Total)", "value": tokens_str},
                {"label": "Cost (USD)", "value": cost_str},
            ]
        )

        if outcome.flags.has_unsupported_claims:
            st.warning("**Flag:** Possible unsupported claims relative to supplied context.")
        if outcome.flags.has_missing_information:
            st.warning("**Flag:** Important requested details appear missing.")

        st.markdown("**Overall Summary:**")
        st.write(outcome.overall_summary)

        exp_df = pd.DataFrame(
            [
                {"Dimension": "Relevance", "Explanation": outcome.explanations.relevance},
                {"Dimension": "Groundedness", "Explanation": outcome.explanations.groundedness},
                {"Dimension": "Completeness", "Explanation": outcome.explanations.completeness},
            ]
        )
        st.dataframe(exp_df, width="stretch", hide_index=True)


def _render_calibration_tab(base_settings, db_path: str) -> None:
    cal_files = discover_dataset_files("calibration")
    if not cal_files:
        st.warning("No calibration dataset found in `data/datasets/`.")
        return

    provider_options = ["mock", "openrouter", "openai_compatible"]
    default_mode = base_settings.resolve_provider_mode()

    with st.form("judge_cal_form"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            selected_ds = st.selectbox(
                "Calibration Dataset",
                options=cal_files,
                format_func=lambda p: p.name,
            )
        with col2:
            threshold = st.slider(
                "Significant Disagreement Threshold (|delta| >=)",
                min_value=1,
                max_value=4,
                value=2,
            )
        with col3:
            provider_mode = st.selectbox(
                "Judge Mode",
                options=provider_options,
                index=provider_options.index(default_mode),
                key="judge_cal_mode",
            )
        with col4:
            cal_model_input = st.text_input(
                "Judge Model ID",
                value=base_settings.openrouter_judge_model,
                key="judge_cal_model",
            )
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            persist = st.checkbox("Persist calibration run to SQLite", value=True)
        with col_c2:
            confirm_live = st.checkbox(
                "Confirm real API calibration calls (may consume credits)",
                value=False,
                key="cal_confirm_live",
            )
        submitted = st.form_submit_button("Run Calibration Analysis", type="primary")

    if submitted:
        if provider_mode != "mock" and not confirm_live:
            st.warning("Check confirmation before calling a real API across the calibration dataset.")
            return
        with st.spinner("Running calibration against human-labelled examples..."):
            try:
                report, stored = run_judge_calibration_suite(
                    selected_ds,
                    disagreement_threshold=threshold,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    model_name=cal_model_input if provider_mode != "mock" else None,
                    persist=persist,
                    db_path=db_path,
                )
            except (
                FileNotFoundError,
                CalibrationDatasetError,
                ValueError,
                ProviderError,
                StorageError,
            ) as exc:
                st.error(f"Calibration failed: {exc}")
                return

        st.info(f"**Calibration Limitations:** {report.limitations_notice}")
        render_provider_mode_banner(
            provider=report.evaluation_method.value,
            model=report.judge_model,
            is_mock=(report.evaluation_method.value == "mock_judge"),
            extra_label=f"Saved run {stored.run_id}" if stored else None,
        )
        render_kpi_row(
            [
                {"label": "Examples Evaluated", "value": f"{report.evaluated_examples} / {report.total_examples}"},
                {"label": "Relevance MAE", "value": f"{report.relevance_mae:.3f}" if report.relevance_mae is not None else "N/A"},
                {
                    "label": "Groundedness MAE",
                    "value": f"{report.groundedness_mae:.3f} (n={report.groundedness_comparable_count})"
                    if report.groundedness_mae is not None
                    else "N/A",
                },
                {"label": "Completeness MAE", "value": f"{report.completeness_mae:.3f}" if report.completeness_mae is not None else "N/A"},
                {
                    "label": "Exact Agreements (R/G/C)",
                    "value": f"{report.relevance_exact_agreements}/{report.groundedness_exact_agreements}/{report.completeness_exact_agreements}",
                },
            ]
        )

        if report.significant_disagreement_ids:
            st.warning(
                "Significant disagreements (|Judge - Human| >= "
                f"{report.disagreement_threshold}): {', '.join(report.significant_disagreement_ids)}"
            )

        items_payload = [item.model_dump(mode="json") for item in report.items]
        with st.container(border=True):
            render_calibration_comparison_chart(items_payload)
        st.dataframe(pd.DataFrame(items_payload), width="stretch", hide_index=True)
