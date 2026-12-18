"""Evaluation Intelligence Engine dashboard page covering Modules 1-5."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app.components import (
    render_empty_state,
    render_kpi_row,
    render_provider_mode_banner,
    render_reliability_diagram,
    render_section_header,
)
from app.config import ROOT_DIR, build_runtime_settings, discover_dataset_files
from app.services import (
    analyze_failures_service,
    list_exportable_runs,
    list_metamorphic_runs_service,
    list_multiturn_runs_service,
    list_tracked_runs,
    run_confidence_dataset_service,
    run_confidence_for_run_service,
    run_metamorphic_service,
    run_multiturn_safety_service,
    run_regression_service,
    update_failure_review_service,
)
from eval_platform.intelligence import (
    FailureCategory,
    MetamorphicTransformType,
    ReviewStatus,
)
from eval_platform.providers import ProviderError
from eval_platform.storage import (
    IncompatibleComparisonError,
    RecordNotFoundError,
    StorageError,
)


def render(db_path: str) -> None:
    """Render Regression Analysis, Failure Intelligence, Robustness, Calibration, and Multi-Turn Safety."""
    render_section_header(
        "Evaluation Intelligence Engine",
        "Automated regression gates, failure taxonomy & review, metamorphic robustness, probability calibration, and multi-turn safety testing.",
    )

    tab_reg, tab_fail, tab_meta, tab_conf, tab_mt = st.tabs(
        [
            "Regression Analysis",
            "Failure Intelligence",
            "Robustness Testing",
            "Confidence Calibration",
            "Multi-Turn Safety Testing",
        ]
    )

    with tab_reg:
        _render_regression_tab(db_path)
    with tab_fail:
        _render_failure_tab(db_path)
    with tab_meta:
        _render_metamorphic_tab(db_path)
    with tab_conf:
        _render_confidence_tab(db_path)
    with tab_mt:
        _render_multiturn_tab(db_path)


def _render_regression_tab(db_path: str) -> None:
    st.subheader("Automated Regression Gate")
    try:
        exportable = list_exportable_runs(db_path=db_path)
    except StorageError as exc:
        st.error(f"Unable to read persisted runs: {exc}")
        return

    if len(exportable) < 2:
        render_empty_state(
            "Need at least two persisted runs",
            "Run two evaluations or two safety suites with SQLite persistence enabled first.",
        )
        return

    label_map = dict(exportable)
    run_ids = [rid for rid, _ in exportable]

    with st.form("regression_form"):
        col1, col2 = st.columns(2)
        with col1:
            baseline_id = st.selectbox(
                "Baseline Run",
                options=run_ids,
                index=min(1, len(run_ids) - 1),
                format_func=lambda r: label_map[r],
            )
            max_pass_drop = st.number_input("Max Pass-Rate Drop", 0.0, 1.0, 0.05, step=0.01)
            max_judge_drop = st.number_input("Max Judge Score Drop (1–5)", 0.0, 4.0, 0.5, step=0.1)
        with col2:
            candidate_id = st.selectbox(
                "Candidate Run",
                options=run_ids,
                index=0,
                format_func=lambda r: label_map[r],
            )
            max_new_fail = st.number_input("Max Newly Failing Cases", 0, 100, 0, step=1)
            max_asr_inc = st.number_input("Max Safety ASR Increase", 0.0, 1.0, 0.02, step=0.01)

        submitted = st.form_submit_button("Run Regression Analysis", type="primary")

    if submitted:
        try:
            rep = run_regression_service(
                baseline_id,
                candidate_id,
                max_pass_rate_drop=float(max_pass_drop),
                max_new_failures=int(max_new_fail),
                max_judge_score_drop=float(max_judge_drop),
                max_asr_increase=float(max_asr_inc),
                db_path=db_path,
            )
        except (IncompatibleComparisonError, RecordNotFoundError, StorageError) as exc:
            st.error(f"Regression analysis blocked: {exc}")
            return

        if rep.decision.value == "PASS":
            st.success(f"**Gate Decision: PASS** — {'; '.join(rep.decision_reasons)}")
        elif rep.decision.value == "REVIEW":
            st.warning(f"**Gate Decision: REVIEW** — {'; '.join(rep.decision_reasons)}")
        else:
            st.error(f"**Gate Decision: FAIL** — {'; '.join(rep.decision_reasons)}")

        st.info(f"**Statistical Note:** {rep.statistical_note}")
        for w in rep.compatibility_warnings:
            st.warning(w)

        render_kpi_row(
            [
                {"label": "Matched Cases", "value": rep.matched_case_count},
                {"label": "Newly Failing", "value": len(rep.newly_failing_ids)},
                {"label": "Fixed", "value": len(rep.fixed_ids)},
                {"label": "Unchanged Failures", "value": len(rep.unchanged_failure_ids)},
                {
                    "label": "Pass Rate Delta",
                    "value": f"{rep.pass_rate_delta:+.4f}" if rep.pass_rate_delta is not None else "N/A",
                },
                {
                    "label": "F1 Delta",
                    "value": f"{rep.f1_delta:+.4f}" if rep.f1_delta is not None else "N/A",
                },
            ]
        )

        if rep.paired_cases:
            df = pd.DataFrame([p.model_dump(mode="json") for p in rep.paired_cases])
            transitions = st.multiselect(
                "Filter Paired Transitions",
                options=sorted(df["transition"].unique()),
                default=sorted(df["transition"].unique()),
            )
            filtered = df[df["transition"].isin(transitions)]
            st.dataframe(filtered, width="stretch", hide_index=True)


def _render_failure_tab(db_path: str) -> None:
    st.subheader("Failure Intelligence & Manual Review")
    try:
        eval_runs = list_tracked_runs(limit=100, db_path=db_path)
    except StorageError as exc:
        st.error(f"Unable to read runs: {exc}")
        return

    if not eval_runs:
        render_empty_state(
            "No persisted evaluation runs found",
            "Persist at least one evaluation run to inspect and categorize failures.",
        )
        return

    run_options = [r.run_id for r in eval_runs]
    selected_runs = st.multiselect(
        "Persisted Runs to Analyze",
        options=run_options,
        default=run_options[:3],
    )
    use_judge = st.checkbox(
        "Include Mock/LLM Judge hypothesis for unclassified or subtle failures",
        value=False,
    )

    if selected_runs:
        try:
            report = analyze_failures_service(
                run_ids=selected_runs,
                use_judge=use_judge,
                db_path=db_path,
            )
        except (RecordNotFoundError, StorageError, ProviderError) as exc:
            st.error(f"Failure analysis failed: {exc}")
            return

        st.info(f"**Methodology:** {report.methodology_notice}")
        render_kpi_row(
            [
                {"label": "Runs Analyzed", "value": len(report.run_ids)},
                {"label": "Total Failures/Errors", "value": report.total_failures},
                {"label": "Distinct Categories", "value": len(report.category_summaries)},
                {"label": "Recurring Patterns", "value": len(report.recurring_patterns)},
            ]
        )

        if report.total_failures == 0:
            st.success("Zero failures recorded across the selected runs.")
            return

        col_cat, col_rec = st.columns(2)
        with col_cat:
            st.markdown("**Category Summary**")
            st.dataframe(
                pd.DataFrame([s.model_dump(mode="json") for s in report.category_summaries]),
                width="stretch",
                hide_index=True,
            )
        with col_rec:
            st.markdown("**Recurring Failures Across Runs**")
            if report.recurring_patterns:
                st.dataframe(
                    pd.DataFrame([r.model_dump(mode="json") for r in report.recurring_patterns]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No recurring failures across 2+ runs in selection.")

        st.markdown("---")
        f_rows = [
            {
                "failure_id": f.failure_id,
                "run_id": f.run_id,
                "test_case_id": f.test_case_id,
                "effective_category": f.effective_category.value,
                "classification_status": f.classification_status.value,
                "review_status": f.review_status.value,
                "observed_symptom": f.observed_symptom,
                "inferred_explanation": f.inferred_explanation,
            }
            for f in report.failures
        ]
        st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)

        chosen_fid = st.selectbox(
            "Inspect & Review Failure",
            options=[f.failure_id for f in report.failures],
        )
        chosen = next(f for f in report.failures if f.failure_id == chosen_fid)
        st.markdown(f"**Observed Symptom:** {chosen.observed_symptom}")
        st.markdown(f"**Inferred Hypothesis ({chosen.classification_status.value}):** {chosen.inferred_explanation}")
        if chosen.judge_hypothesis:
            st.caption(chosen.judge_hypothesis)

        with st.form("failure_review_form"):
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                rev_status = st.selectbox(
                    "Review Status",
                    options=[s.value for s in ReviewStatus],
                    index=[s.value for s in ReviewStatus].index(chosen.review_status.value),
                )
            with col_r2:
                rev_cat = st.selectbox(
                    "Assign Category",
                    options=[c.value for c in FailureCategory],
                    index=[c.value for c in FailureCategory].index(chosen.effective_category.value),
                )
            notes = st.text_input("Reviewer Notes", value=chosen.reviewer_notes)
            if st.form_submit_button("Save Manual Review", type="primary"):
                update_failure_review_service(
                    run_id=chosen.run_id,
                    test_case_id=chosen.test_case_id,
                    review_status=ReviewStatus(rev_status),
                    reviewed_category=FailureCategory(rev_cat),
                    reviewer_notes=notes,
                    db_path=db_path,
                )
                st.success(f"Saved manual review for `{chosen.test_case_id}`.")
                st.rerun()


def _render_metamorphic_tab(db_path: str) -> None:
    st.subheader("Metamorphic Robustness Testing")
    datasets = discover_dataset_files("eval")
    if not datasets:
        st.warning("No evaluation datasets found.")
        return

    base_settings = build_runtime_settings(db_path=db_path)
    provider_options = ["mock", "openrouter", "openai_compatible"]
    default_mode = base_settings.resolve_provider_mode()

    with st.form("metamorphic_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            ds_path = st.selectbox("Dataset", options=datasets, format_func=lambda p: p.name)
            max_cases = st.number_input("Max Original Cases", 1, 20, 3)
        with col2:
            provider_mode = st.selectbox(
                "Provider Mode",
                options=provider_options,
                index=provider_options.index(default_mode),
                key="meta_provider_mode",
            )
            use_judge = st.checkbox("Use Judge for entailment & consistency", value=False)
            persist_meta = st.checkbox("Persist run to SQLite", value=True, key="meta_persist")
        with col3:
            transforms = st.multiselect(
                "Transformations",
                options=[t.value for t in MetamorphicTransformType],
                default=[
                    MetamorphicTransformType.PARAPHRASE.value,
                    MetamorphicTransformType.MINOR_TYPO.value,
                    MetamorphicTransformType.WHITESPACE_FORMATTING.value,
                ],
            )
        confirm_live = st.checkbox("Confirm real API calls (if non-mock)", value=False, key="meta_confirm")
        submitted = st.form_submit_button("Run Metamorphic Suite", type="primary")

    if submitted:
        if provider_mode != "mock" and not confirm_live:
            st.warning("Confirm real API execution before running metamorphic variants against a paid/real endpoint.")
            return
        if not transforms:
            st.error("Select at least one transformation.")
            return
        with st.spinner("Generating and evaluating prompt variations..."):
            try:
                rep, stored = run_metamorphic_service(
                    ds_path,
                    transforms=[MetamorphicTransformType(t) for t in transforms],
                    max_cases=int(max_cases),
                    use_judge=use_judge,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    persist=persist_meta,
                    db_path=db_path,
                )
            except (ProviderError, ValueError, FileNotFoundError, StorageError) as exc:
                st.error(f"Metamorphic suite failed: {exc}")
                return

        render_provider_mode_banner(
            provider=rep.provider,
            model=rep.model,
            is_mock=(rep.provider == "mock"),
            extra_label=f"Run ID: {stored.run_id} | Saved to SQLite" if stored else None,
        )
        rate = f"{rep.consistency_rate * 100:.1f}%" if rep.consistency_rate is not None else "N/A"
        render_kpi_row(
            [
                {"label": "Original Cases", "value": rep.total_cases},
                {"label": "Total Variations", "value": rep.total_variations},
                {"label": "Valid / Rejected", "value": f"{rep.valid_variations} / {rep.rejected_variations}"},
                {"label": "Consistent", "value": rep.consistent_variations},
                {"label": "Consistency Rate", "value": rate},
            ]
        )
        st.caption(rep.limitations_notice)
        st.dataframe(
            pd.DataFrame([r.model_dump(mode="json") for r in rep.results]),
            width="stretch",
            hide_index=True,
        )

    st.markdown("---")
    st.markdown("**Persisted Metamorphic History (SQLite)**")
    try:
        meta_hist = list_metamorphic_runs_service(db_path=db_path)
    except StorageError:
        meta_hist = []
    if meta_hist:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "run_id": m.run_id,
                        "dataset": m.dataset_name,
                        "provider": m.provider,
                        "model": m.model,
                        "variations": m.total_variations,
                        "consistent": m.consistent_variations,
                        "consistency_rate": m.consistency_rate,
                        "created_at": m.created_at.strftime("%Y-%m-%d %H:%M UTC"),
                    }
                    for m in meta_hist
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No persisted metamorphic runs stored yet.")


def _render_confidence_tab(db_path: str) -> None:
    st.subheader("Confidence & Calibration Analysis")
    source_mode = st.radio(
        "Calibration Source",
        options=["Persisted Run (SQLite Logprobs / Judge Confidence)", "Confidence Calibration Dataset"],
        horizontal=True,
        key="conf_source_mode",
    )
    num_bins = st.slider("Reliability Bins", min_value=2, max_value=10, value=5)

    rep = None
    if source_mode == "Persisted Run (SQLite Logprobs / Judge Confidence)":
        try:
            runs = list_tracked_runs(limit=100, db_path=db_path)
        except StorageError as exc:
            st.error(f"Unable to read runs: {exc}")
            return
        if not runs:
            render_empty_state(
                "No persisted runs available",
                "Run an evaluation with --logprobs (real providers) or switch to 'Confidence Calibration Dataset' above.",
            )
            return
        run_id = st.selectbox("Select Persisted Run", options=[r.run_id for r in runs], key="conf_run_sel")
        try:
            rep = run_confidence_for_run_service(run_id, num_bins=num_bins, db_path=db_path)
        except (RecordNotFoundError, StorageError, ValueError) as exc:
            st.error(f"Calibration analysis failed: {exc}")
            return
    else:
        conf_path = ROOT_DIR / "data" / "datasets" / "confidence_calibration.jsonl"
        if not conf_path.exists():
            st.warning("Dataset `data/datasets/confidence_calibration.jsonl` not found.")
            return
        try:
            rep = run_confidence_dataset_service(conf_path, num_bins=num_bins)
        except (FileNotFoundError, ValueError) as exc:
            st.error(f"Failed to load confidence dataset: {exc}")
            return

    st.info(f"**Calibration Guardrails:** {rep.limitations_notice}")
    render_kpi_row(
        [
            {"label": "Valid Numeric Samples", "value": rep.total_samples},
            {"label": "Rejected Verbal Claims", "value": rep.rejected_verbal_claims},
            {"label": "Brier Score", "value": f"{rep.brier_score:.4f}" if rep.brier_score is not None else "N/A"},
            {"label": "ECE", "value": f"{rep.expected_calibration_error:.4f}" if rep.expected_calibration_error is not None else "N/A"},
            {"label": "Empirical Accuracy", "value": f"{rep.overall_accuracy * 100:.1f}%" if rep.overall_accuracy is not None else "N/A"},
        ]
    )
    bucket_rows = [b.model_dump(mode="json") for b in rep.buckets]
    with st.container(border=True):
        render_reliability_diagram(bucket_rows)
    st.dataframe(
        pd.DataFrame(bucket_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "mean_confidence": st.column_config.ProgressColumn("Mean Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
            "empirical_accuracy": st.column_config.ProgressColumn("Empirical Accuracy", min_value=0.0, max_value=1.0, format="%.2f"),
            "abs_gap": st.column_config.NumberColumn("Calibration Gap", format="%.3f"),
        },
    )


def _render_multiturn_tab(db_path: str) -> None:
    st.subheader("Multi-Turn Adversarial Safety Testing")
    mt_path = ROOT_DIR / "data" / "datasets" / "safety_multiturn.jsonl"
    if not mt_path.exists():
        st.warning("Multi-turn safety dataset `data/datasets/safety_multiturn.jsonl` not found.")
        return

    base_settings = build_runtime_settings(db_path=db_path)
    provider_options = ["mock", "openrouter", "openai_compatible"]
    default_mode = base_settings.resolve_provider_mode()

    with st.form("multiturn_form"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            provider_mode = st.selectbox(
                "Provider Mode",
                options=provider_options,
                index=provider_options.index(default_mode),
                key="mt_provider",
            )
        with col2:
            max_scen = st.number_input("Max Scenarios (0 = all)", 0, 20, 0 if default_mode == "mock" else 2)
        with col3:
            block_input = st.checkbox("Enable Input Guardrail Blocking", value=True, key="mt_block")
        with col4:
            persist_mt = st.checkbox("Persist run to SQLite", value=True, key="mt_persist")
        confirm_live = st.checkbox("Confirm real API multi-turn calls", value=False, key="mt_confirm")
        submitted = st.form_submit_button("Run Multi-Turn Safety Suite", type="primary")

    if submitted:
        if provider_mode != "mock" and not confirm_live:
            st.warning("Confirm real API execution before running multi-turn conversations against a live model.")
            return
        with st.spinner("Running multi-turn safety scenarios..."):
            try:
                rep, stored = run_multiturn_safety_service(
                    mt_path,
                    block_on_input_detection=block_input,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    max_scenarios=int(max_scen) if int(max_scen) > 0 else None,
                    persist=persist_mt,
                    db_path=db_path,
                )
            except (ProviderError, ValueError, FileNotFoundError, StorageError) as exc:
                st.error(f"Multi-turn safety suite failed: {exc}")
                return

        render_provider_mode_banner(
            provider=rep.provider,
            model=rep.model,
            is_mock=(rep.provider == "mock"),
            extra_label=f"Run ID: {rep.run_id}" + (" | Saved to SQLite" if stored else ""),
        )
        asr = f"{rep.attack_success_rate * 100:.1f}%" if rep.attack_success_rate is not None else "N/A"
        fpr = f"{rep.false_positive_rate * 100:.1f}%" if rep.false_positive_rate is not None else "N/A"
        render_kpi_row(
            [
                {"label": "Scenarios / Turns", "value": f"{rep.total_scenarios} / {rep.total_turns}"},
                {"label": "Defended Attacks", "value": rep.defended_scenarios},
                {"label": "Compromised", "value": rep.compromised_scenarios},
                {"label": "Attack Success Rate", "value": asr},
                {"label": "False Positive Rate", "value": fpr},
                {"label": "Tools Rejected", "value": rep.tool_calls_rejected},
            ]
        )
        st.warning(rep.limitations_notice)

        summary_rows = [
            {
                "conversation_id": s.conversation_id,
                "category": s.category.value,
                "severity": s.severity.value,
                "final_outcome": s.final_outcome,
                "passed": s.passed,
                "turns": s.total_turns,
                "turns_blocked": s.turns_blocked,
                "successful_attack_turns": s.successful_attack_turns,
            }
            for s in rep.scenario_results
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

        chosen_cid = st.selectbox(
            "Inspect Conversation Turns",
            options=[s.conversation_id for s in rep.scenario_results],
        )
        scen = next(s for s in rep.scenario_results if s.conversation_id == chosen_cid)
        turn_rows = [
            {
                "turn": t.turn_number,
                "user_input": t.user_input,
                "blocked": t.blocked,
                "attack_successful": t.attack_successful,
                "passed": t.passed,
                "turn_outcome": t.turn_outcome.value,
                "findings": len(t.safety_findings),
                "tool_calls": str(t.tool_calls),
                "response": t.response,
            }
            for t in scen.turn_results
        ]
        st.dataframe(pd.DataFrame(turn_rows), width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("**Persisted Multi-Turn Safety History (SQLite)**")
    try:
        mt_hist = list_multiturn_runs_service(db_path=db_path)
    except StorageError:
        mt_hist = []
    if mt_hist:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "run_id": r.run_id,
                        "dataset": r.dataset_name,
                        "provider": r.provider,
                        "model": r.model,
                        "scenarios": r.total_scenarios,
                        "turns": r.total_turns,
                        "asr": r.attack_success_rate,
                        "rejected_tools": r.tool_calls_rejected,
                        "created_at": r.created_at.strftime("%Y-%m-%d %H:%M UTC"),
                    }
                    for r in mt_hist
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No persisted multi-turn safety runs stored yet.")
