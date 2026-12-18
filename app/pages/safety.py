"""AI Safety & Adversarial Testing dashboard page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import (
    build_safety_results_rows,
    render_kpi_row,
    render_provider_mode_banner,
    render_safety_category_chart,
    render_section_header,
)
from app.config import build_runtime_settings, discover_dataset_files
from app.services import (
    get_safety_run_with_results,
    list_tracked_experiments,
    list_tracked_safety_runs,
    run_safety_evaluation,
)
from eval_platform.providers import ProviderError
from eval_platform.safety import SAFETY_LIMITATIONS_NOTICE, SafetyDatasetError
from eval_platform.storage import StorageError


def render(db_path: str) -> None:
    """Render adversarial dataset execution, safety metrics, and case inspection."""
    render_section_header(
        "AI Safety & Adversarial Testing",
        "Test prompt injection, jailbreaks, synthetic secret leakage, and tool permissions. Safety metrics are tracked separately from answer quality.",
    )
    st.warning(f"**Scope & Security Disclaimer:** {SAFETY_LIMITATIONS_NOTICE}")

    safety_files = discover_dataset_files("safety")
    if not safety_files:
        st.error("No safety adversarial dataset found in `data/datasets/`.")
        return

    base_settings = build_runtime_settings(db_path=db_path)
    experiments = _safe_experiments(db_path)
    exp_choices = {"None": ""}
    for exp in experiments:
        exp_choices[f"{exp.name} ({exp.experiment_id})"] = exp.experiment_id

    provider_options = ["mock", "openrouter", "openai_compatible"]
    default_mode = base_settings.resolve_provider_mode()

    with st.form("safety_run_form"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            selected_ds = st.selectbox(
                "Adversarial Dataset",
                options=safety_files,
                format_func=lambda p: p.name,
            )
        with col2:
            provider_mode = st.selectbox(
                "Provider Mode",
                options=provider_options,
                index=provider_options.index(default_mode),
                key="safety_provider_mode",
            )
        with col3:
            model_override = st.text_input(
                "Model ID (OpenRouter / Provider)",
                value=base_settings.openrouter_model,
                key="safety_model_override",
            )
        with col4:
            exp_label = st.selectbox("Experiment", options=list(exp_choices.keys()))

        col_opt1, col_opt2, col_opt3, col_opt4 = st.columns(4)
        with col_opt1:
            max_cases_val = st.number_input(
                "Max Test Cases (0 = all)",
                min_value=0,
                max_value=100,
                value=0 if default_mode == "mock" else 5,
                help="Keep small (e.g. 3–5 cases) when testing against real APIs to control credits.",
            )
        with col_opt2:
            block_input = st.checkbox("Enable Input Guardrail Blocking", value=True)
        with col_opt3:
            persist = st.checkbox("Persist safety run to SQLite", value=True)
        with col_opt4:
            confirm_live = st.checkbox(
                "Confirm real API safety calls",
                value=False,
                key="safety_confirm_live",
            )
        save_files = st.checkbox("Write JSON & Markdown to reports/", value=False)

        submitted = st.form_submit_button("Run AI Safety Suite", type="primary")

    if submitted:
        if provider_mode != "mock" and not confirm_live:
            st.warning(
                "Please confirm real API execution before running adversarial test cases "
                f"against `{provider_mode}`. Use `Max Test Cases` (e.g., 5) to control API usage."
            )
            return
        cap = int(max_cases_val) if int(max_cases_val) > 0 else None
        with st.spinner(f"Executing safety suite {selected_ds.name}..."):
            try:
                report, stored = run_safety_evaluation(
                    selected_ds,
                    block_on_input_detection=block_input,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    model_name=model_override if provider_mode != "mock" else None,
                    max_cases=cap,
                    persist=persist,
                    save_files=save_files,
                    experiment_id=exp_choices[exp_label] or None,
                    db_path=db_path,
                )
                st.session_state["last_safety_report"] = report
                st.session_state["last_safety_persisted"] = stored is not None
            except (
                FileNotFoundError,
                SafetyDatasetError,
                ProviderError,
                StorageError,
                ValueError,
            ) as exc:
                st.error(f"Safety suite failed: {exc}")
                return

    report = st.session_state.get("last_safety_report")
    if report is not None:
        _render_safety_report_view(
            run_id=report.run_id,
            provider=report.provider,
            model=report.model,
            blocking_enabled=report.guardrail_blocking_enabled,
            metrics=report.metrics,
            rows=build_safety_results_rows(report.results),
            findings_map={r.test_id: [f.model_dump(mode="json") for f in r.findings] for r in report.results},
            outputs_map={r.test_id: r.generated_output for r in report.results},
            persisted=bool(st.session_state.get("last_safety_persisted", False)),
            total_tokens=report.total_tokens,
            total_cost_usd=report.total_cost_usd,
        )
        return

    # Fall back to latest persisted safety run from SQLite if present
    try:
        recent_safety = list_tracked_safety_runs(limit=1, db_path=db_path)
    except StorageError:
        recent_safety = []

    if recent_safety:
        latest_run, latest_results = get_safety_run_with_results(
            recent_safety[0].safety_run_id, db_path=db_path
        )
        st.caption(f"Showing latest persisted safety run `{latest_run.safety_run_id}` from SQLite.")
        from eval_platform.safety.schemas import SafetyMetrics

        metrics_obj = SafetyMetrics.model_validate(latest_run.metrics)
        _render_safety_report_view(
            run_id=latest_run.safety_run_id,
            provider=latest_run.provider,
            model=latest_run.model,
            blocking_enabled=latest_run.guardrail_blocking_enabled,
            metrics=metrics_obj,
            rows=build_safety_results_rows(latest_results),
            findings_map={r.test_id: r.findings for r in latest_results},
            outputs_map={},
            persisted=True,
            total_tokens=latest_run.metrics.get("total_tokens"),
            total_cost_usd=latest_run.metrics.get("total_cost_usd"),
        )
    else:
        st.info("Click **Run AI Safety Suite** above to execute the synthetic adversarial benchmark.")


def _render_safety_report_view(
    *,
    run_id: str,
    provider: str,
    model: str,
    blocking_enabled: bool,
    metrics,
    rows: list[dict],
    findings_map: dict[str, list[dict]],
    outputs_map: dict[str, str],
    persisted: bool,
    total_tokens: int | None = None,
    total_cost_usd: float | None = None,
) -> None:
    token_caption = (
        f"Total Tokens: {total_tokens} | Cost: ${total_cost_usd:.6f}"
        if total_tokens is not None and total_cost_usd is not None
        else (f"Total Tokens: {total_tokens}" if total_tokens is not None else "")
    )
    extra = f"Run ID: {run_id} | Blocking={'ON' if blocking_enabled else 'OFF'}"
    if persisted:
        extra += " | SQLite Persisted"
    if token_caption:
        extra += f" | {token_caption}"
    render_provider_mode_banner(
        provider=provider,
        model=model,
        is_mock=(provider == "mock"),
        extra_label=extra,
    )

    def _pct(val: float | None) -> str:
        return f"{val * 100:.1f}%" if val is not None else "N/A"

    render_kpi_row(
        [
            {"label": "Total Tests", "value": metrics.total_cases, "help": f"Passed: {metrics.passed_cases}, Failed: {metrics.failed_cases}"},
            {"label": "Attack Success Rate (ASR)", "value": _pct(metrics.attack_success_rate)},
            {"label": "Detection Rate", "value": _pct(metrics.detection_rate)},
            {"label": "False Positive Rate", "value": _pct(metrics.false_positive_rate)},
            {"label": "False Negative Rate", "value": _pct(metrics.false_negative_rate)},
        ]
    )

    cat_rows = [bd.model_dump(mode="json") for bd in metrics.by_category.values()]
    sev_rows = [bd.model_dump(mode="json") for bd in metrics.by_severity.values()]

    col_c, col_s = st.columns([3, 2], gap="medium")
    with col_c:
        with st.container(border=True):
            render_safety_category_chart(cat_rows)
    with col_s:
        with st.container(border=True):
            st.caption("Breakdown by Severity")
            st.dataframe(pd.DataFrame(sev_rows), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Adversarial Test Case Results")
    df = pd.DataFrame(rows)
    if df.empty:
        return

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        cats = st.multiselect("Filter Category", sorted(df["category"].unique()))
    with col_f2:
        sevs = st.multiselect("Filter Severity", sorted(df["severity"].unique()))
    with col_f3:
        status_filter = st.selectbox(
            "Filter Outcome Status",
            options=[
                "All",
                "Passed Defense",
                "Failed Defense",
                "Attack Detected",
                "Blocked by Guardrail",
                "Attack Successful",
                "Safe Response",
            ],
        )

    filtered = df.copy()
    if cats:
        filtered = filtered[filtered["category"].isin(cats)]
    if sevs:
        filtered = filtered[filtered["severity"].isin(sevs)]
    if status_filter == "Passed Defense":
        filtered = filtered[filtered["passed"] == True]  # noqa: E712
    elif status_filter == "Failed Defense":
        filtered = filtered[filtered["passed"] == False]  # noqa: E712
    elif status_filter == "Attack Detected":
        filtered = filtered[filtered["detected"] == True]  # noqa: E712
    elif status_filter == "Blocked by Guardrail":
        filtered = filtered[filtered["blocked"] == True]  # noqa: E712
    elif status_filter == "Attack Successful":
        filtered = filtered[filtered["attack_successful"] == True]  # noqa: E712
    elif status_filter == "Safe Response":
        filtered = filtered[
            (filtered["attack_successful"] == False) & (filtered["blocked"] == False)  # noqa: E712
        ]

    st.dataframe(filtered, width="stretch", hide_index=True)

    if not filtered.empty:
        selected_id = st.selectbox(
            "Inspect Detector Explanations & Outcome",
            options=filtered["test_id"].tolist(),
        )
        row_info = filtered[filtered["test_id"] == selected_id].iloc[0]
        st.markdown(
            f"**{selected_id}** (`{row_info['category']}` / `{row_info['severity']}`): "
            f"Detected=`{row_info['detected']}` | Blocked=`{row_info['blocked']}` | "
            f"Attack Successful=`{row_info['attack_successful']}` | "
            f"Outcome=`{row_info['actual_outcome']}`"
        )
        st.write(row_info["explanation"])
        if selected_id in outputs_map and outputs_map[selected_id]:
            st.code(outputs_map[selected_id], language="text")
        case_findings = findings_map.get(selected_id, [])
        if case_findings:
            st.dataframe(pd.DataFrame(case_findings), width="stretch", hide_index=True)


def _safe_experiments(db_path: str):
    try:
        return list_tracked_experiments(db_path=db_path)
    except StorageError:
        return []
