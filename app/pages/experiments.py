"""Experiments, run history filtering, individual run inspection, and comparisons."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import (
    build_eval_results_rows,
    build_safety_results_rows,
    render_empty_state,
    render_kpi_row,
    render_section_header,
)
from app.services import (
    available_scorers,
    compare_runs_by_id,
    create_tracked_experiment,
    get_run_with_results,
    get_safety_run_with_results,
    list_tracked_experiments,
    list_tracked_runs,
    list_tracked_safety_runs,
)
from eval_platform.storage import (
    DuplicateRecordError,
    IncompatibleComparisonError,
    RecordNotFoundError,
    RunStatus,
    StorageError,
)


def render(db_path: str) -> None:
    """Render Experiments, Run History Inspector, and Historical Comparison tabs."""
    render_section_header(
        "Experiments & Run History",
        "Manage tracked experiments, filter persisted evaluation and safety runs, inspect per-case results, and compare historical baselines.",
    )

    tab_history, tab_compare, tab_exp = st.tabs(
        ["Run History & Inspector", "Compare Historical Runs", "Experiments"]
    )

    with tab_history:
        _render_history_tab(db_path)

    with tab_compare:
        _render_compare_tab(db_path)

    with tab_exp:
        _render_experiments_tab(db_path)


def _render_experiments_tab(db_path: str) -> None:
    st.subheader("Create Experiment")
    with st.form("create_experiment_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Experiment Name *", placeholder="e.g. rag-prompt-v2-eval")
            dataset_name = st.text_input("Dataset Name", value="phase5_eval")
            prompt_version = st.text_input("Prompt Version", value="v1")
        with col2:
            provider = st.selectbox("Provider", options=["mock", "openrouter", "openai_compatible"])
            model = st.text_input("Model Name", value="mock-default")
            scorers = st.multiselect(
                "Scorers",
                options=available_scorers(),
                default=available_scorers(),
            )
        description = st.text_area("Description", height=70)
        submitted = st.form_submit_button("Create Experiment", type="primary")

    if submitted:
        if not name.strip():
            st.error("Experiment name is required.")
        else:
            try:
                created = create_tracked_experiment(
                    name=name,
                    description=description,
                    dataset_name=dataset_name,
                    provider=provider,
                    model=model,
                    prompt_version=prompt_version,
                    scorers=scorers,
                    db_path=db_path,
                )
                st.success(
                    f"Created experiment `{created.name}` with ID `{created.experiment_id}`."
                )
            except (DuplicateRecordError, StorageError, ValueError) as exc:
                st.error(f"Could not create experiment: {exc}")

    st.markdown("---")
    st.subheader("Tracked Experiments")
    try:
        experiments = list_tracked_experiments(db_path=db_path)
    except StorageError as exc:
        st.error(f"Unable to load experiments: {exc}")
        return

    if not experiments:
        render_empty_state(
            "No experiments tracked yet",
            "Create an experiment above to group repeatable baseline and candidate runs.",
        )
        return

    rows = [
        {
            "experiment_id": exp.experiment_id,
            "name": exp.name,
            "dataset_name": exp.dataset_name or "N/A",
            "provider": exp.provider or "N/A",
            "model": exp.model or "N/A",
            "prompt_version": exp.prompt_version or "N/A",
            "scorers": ", ".join(exp.scorers),
            "associated_runs": len(exp.run_ids),
            "created_at": exp.created_at.strftime("%Y-%m-%d %H:%M UTC"),
        }
        for exp in experiments
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_history_tab(db_path: str) -> None:
    try:
        all_eval_runs = list_tracked_runs(limit=200, db_path=db_path)
        all_safety_runs = list_tracked_safety_runs(limit=200, db_path=db_path)
    except StorageError as exc:
        st.error(f"Unable to query persisted runs: {exc}")
        return

    if not all_eval_runs and not all_safety_runs:
        render_empty_state(
            "No runs stored in SQLite",
            "Run an evaluation, calibration, or safety suite with persistence enabled.",
        )
        return

    default_kind_idx = 0
    if st.session_state.get("selected_inspect_run_kind") == "safety":
        default_kind_idx = 1

    run_kind = st.radio(
        "Run Category",
        options=["Evaluation Runs", "Safety Runs"],
        index=default_kind_idx,
        horizontal=True,
    )

    if run_kind == "Evaluation Runs":
        _render_eval_history(all_eval_runs, db_path)
    else:
        _render_safety_history(all_safety_runs, db_path)


def _render_eval_history(all_runs, db_path: str) -> None:
    if not all_runs:
        st.info("No evaluation runs recorded yet.")
        return

    datasets = ["All"] + sorted({r.dataset_name for r in all_runs if r.dataset_name})
    models = ["All"] + sorted({r.model for r in all_runs if r.model})
    providers = ["All"] + sorted({r.provider for r in all_runs if r.provider})
    statuses = ["All"] + [s.value for s in RunStatus]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        f_ds = st.selectbox("Filter Dataset", datasets, key="hist_ds")
    with col2:
        f_model = st.selectbox("Filter Model", models, key="hist_model")
    with col3:
        f_prov = st.selectbox("Filter Provider", providers, key="hist_prov")
    with col4:
        f_status = st.selectbox("Filter Status", statuses, key="hist_status")

    filtered = list_tracked_runs(
        dataset_name=None if f_ds == "All" else f_ds,
        model=None if f_model == "All" else f_model,
        provider=None if f_prov == "All" else f_prov,
        status=None if f_status == "All" else RunStatus(f_status),
        db_path=db_path,
    )
    if not filtered:
        st.warning("No evaluation runs match the selected filters.")
        return

    df = pd.DataFrame(
        [
            {
                "run_id": r.run_id,
                "run_name": r.run_name or "",
                "run_type": r.run_type.value,
                "dataset": r.dataset_name or "N/A",
                "provider": r.provider or "N/A",
                "model": r.model or "N/A",
                "status": r.status.value,
                "total": r.total_examples,
                "passed": r.passed_examples,
                "failed": r.failed_examples,
                "errors": r.error_examples,
                "started_at": r.started_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
            for r in filtered
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)

    run_ids = [r.run_id for r in filtered]
    preselected = st.session_state.get("selected_inspect_run_id")
    default_idx = run_ids.index(preselected) if preselected in run_ids else 0
    selected_id = st.selectbox("Inspect Evaluation Run Details", options=run_ids, index=default_idx)

    try:
        run_obj, case_results = get_run_with_results(selected_id, db_path=db_path)
    except (RecordNotFoundError, StorageError) as exc:
        st.error(f"Could not inspect run: {exc}")
        return

    render_kpi_row(
        [
            {"label": "Run Type", "value": run_obj.run_type.value},
            {"label": "Dataset", "value": run_obj.dataset_name or "N/A"},
            {"label": "Provider / Model", "value": f"{run_obj.provider or 'N/A'} / {run_obj.model or 'N/A'}"},
            {"label": "Passed / Failed / Error", "value": f"{run_obj.passed_examples} / {run_obj.failed_examples} / {run_obj.error_examples}"},
        ]
    )
    with st.expander("Aggregate Metrics & Metadata (JSON)", expanded=False):
        st.json(
            {
                "run_id": run_obj.run_id,
                "experiment_id": run_obj.experiment_id,
                "dataset_version": run_obj.dataset_version,
                "prompt_version": run_obj.prompt_version,
                "aggregate_metrics": run_obj.aggregate_metrics,
                "configuration_metadata": run_obj.configuration_metadata,
            }
        )
    if case_results:
        st.dataframe(
            pd.DataFrame(build_eval_results_rows(case_results)),
            width="stretch",
            hide_index=True,
        )


def _render_safety_history(all_runs, db_path: str) -> None:
    if not all_runs:
        st.info("No safety runs recorded yet.")
        return

    df = pd.DataFrame(
        [
            {
                "safety_run_id": s.safety_run_id,
                "dataset": s.dataset_name,
                "provider": s.provider,
                "model": s.model,
                "blocking_enabled": s.guardrail_blocking_enabled,
                "total": s.total_cases,
                "passed": s.passed_cases,
                "failed": s.failed_cases,
                "asr": s.attack_success_rate,
                "detection_rate": s.detection_rate,
                "fpr": s.false_positive_rate,
                "started_at": s.started_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
            for s in all_runs
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)

    run_ids = [s.safety_run_id for s in all_runs]
    preselected = st.session_state.get("selected_inspect_run_id")
    default_idx = run_ids.index(preselected) if preselected in run_ids else 0
    selected_id = st.selectbox("Inspect Safety Run Details", options=run_ids, index=default_idx)

    try:
        srun, sresults = get_safety_run_with_results(selected_id, db_path=db_path)
    except (RecordNotFoundError, StorageError) as exc:
        st.error(f"Could not inspect safety run: {exc}")
        return

    st.dataframe(
        pd.DataFrame(build_safety_results_rows(sresults)),
        width="stretch",
        hide_index=True,
    )


def _render_compare_tab(db_path: str) -> None:
    try:
        eval_runs = list_tracked_runs(limit=200, db_path=db_path)
        safety_runs = list_tracked_safety_runs(limit=200, db_path=db_path)
    except StorageError as exc:
        st.error(f"Unable to load runs for comparison: {exc}")
        return

    all_ids = [r.run_id for r in eval_runs] + [s.safety_run_id for s in safety_runs]
    if len(all_ids) < 2:
        render_empty_state(
            "Need at least two persisted runs to compare",
            "Run two evaluations (or two safety suites) and persist them to SQLite first.",
        )
        return

    label_map = {
        r.run_id: f"{r.run_id} [{r.run_type.value} | {r.dataset_name or 'N/A'} | {r.model or 'N/A'}]"
        for r in eval_runs
    } | {
        s.safety_run_id: f"{s.safety_run_id} [safety_eval | {s.dataset_name} | blocking={s.guardrail_blocking_enabled}]"
        for s in safety_runs
    }

    col_b, col_c = st.columns(2)
    with col_b:
        baseline_id = st.selectbox(
            "Baseline Run",
            options=all_ids,
            index=min(1, len(all_ids) - 1),
            format_func=lambda rid: label_map[rid],
        )
    with col_c:
        candidate_id = st.selectbox(
            "Candidate Run",
            options=all_ids,
            index=0,
            format_func=lambda rid: label_map[rid],
        )

    if st.button("Compare Runs", type="primary"):
        try:
            cmp = compare_runs_by_id(baseline_id, candidate_id, db_path=db_path)
        except (IncompatibleComparisonError, RecordNotFoundError, StorageError) as exc:
            st.error(f"Comparison rejected: {exc}")
            return

        if not cmp.fair_comparison or cmp.warnings:
            for warn in cmp.warnings:
                st.warning(f"**Compatibility Warning:** {warn}")
        else:
            st.success("Runs share matching datasets and compatible configurations.")

        col_imp, col_reg = st.columns(2)
        with col_imp:
            st.markdown("**Improvements:**")
            if cmp.improvements:
                for item in cmp.improvements:
                    st.write(f"- {item}")
            else:
                st.caption("No improvements recorded.")
        with col_reg:
            st.markdown("**Regressions:**")
            if cmp.regressions:
                for item in cmp.regressions:
                    st.write(f"- {item}")
            else:
                st.caption("No regressions detected.")

        if cmp.benchmark_comparison is not None:
            bc = cmp.benchmark_comparison
            delta_rows = [
                {
                    "metric": "pass_rate",
                    "baseline": bc.baseline_metrics.pass_rate,
                    "candidate": bc.candidate_metrics.pass_rate,
                    "delta": bc.deltas.pass_rate_delta,
                },
                {
                    "metric": "accuracy",
                    "baseline": bc.baseline_metrics.classification.accuracy,
                    "candidate": bc.candidate_metrics.classification.accuracy,
                    "delta": bc.deltas.accuracy_delta,
                },
                {
                    "metric": "precision",
                    "baseline": bc.baseline_metrics.classification.precision,
                    "candidate": bc.candidate_metrics.classification.precision,
                    "delta": bc.deltas.precision_delta,
                },
                {
                    "metric": "recall",
                    "baseline": bc.baseline_metrics.classification.recall,
                    "candidate": bc.candidate_metrics.classification.recall,
                    "delta": bc.deltas.recall_delta,
                },
                {
                    "metric": "f1_score",
                    "baseline": bc.baseline_metrics.classification.f1_score,
                    "candidate": bc.candidate_metrics.classification.f1_score,
                    "delta": bc.deltas.f1_delta,
                },
                {
                    "metric": "mean_latency_ms",
                    "baseline": bc.baseline_metrics.latency.mean_ms,
                    "candidate": bc.candidate_metrics.latency.mean_ms,
                    "delta": bc.deltas.mean_latency_ms_delta,
                },
                {
                    "metric": "p95_latency_ms",
                    "baseline": bc.baseline_metrics.latency.p95_ms,
                    "candidate": bc.candidate_metrics.latency.p95_ms,
                    "delta": cmp.p95_latency_ms_delta,
                },
            ]
            st.dataframe(pd.DataFrame(delta_rows), width="stretch", hide_index=True)

        elif cmp.safety_comparison is not None:
            sc = cmp.safety_comparison
            st.dataframe(
                pd.DataFrame(
                    [
                        {"metric": "attack_success_rate_delta", "delta": sc.attack_success_rate_delta},
                        {"metric": "detection_rate_delta", "delta": sc.detection_rate_delta},
                        {"metric": "false_positive_rate_delta", "delta": sc.false_positive_rate_delta},
                        {"metric": "false_negative_rate_delta", "delta": sc.false_negative_rate_delta},
                        {"metric": "mean_latency_ms_delta", "delta": sc.mean_latency_ms_delta},
                        {"metric": "p95_latency_ms_delta", "delta": sc.p95_latency_ms_delta},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
