"""Interactive evaluation and dataset evaluation runner page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import (
    build_eval_results_rows,
    render_kpi_row,
    render_provider_mode_banner,
    render_section_header,
)
from app.config import build_runtime_settings, discover_dataset_files
from app.services import (
    available_scorers,
    count_dataset_cases,
    list_tracked_experiments,
    run_dataset_evaluation,
    run_interactive_evaluation,
)
from eval_platform.datasets import DatasetValidationError
from eval_platform.judge import GroundednessStatus, JudgeFailure
from eval_platform.providers import ProviderError
from eval_platform.rag import DocumentLoadError
from eval_platform.storage import StorageError

_SAMPLE_ANSWERS: dict[str, dict[str, str]] = {
    "Custom / enter manually": {
        "question": "What does HTTP 201 mean?",
        "answer": "HTTP 201 Created means the request succeeded and a new resource was created (source: http_rest.md).",
        "context": "http_rest.md: A 201 Created status code indicates that the request has been fulfilled and resulted in one or more new resources being created.",
        "phrases": "201, Created, new resource",
    },
    "JSON status summary (valid JSON)": {
        "question": "Return a JSON summary for HTTP 201.",
        "answer": '{"status": 201, "meaning": "Created"}',
        "context": "",
        "phrases": "",
    },
    "Malformed answer example (for failure inspection)": {
        "question": "What does HTTP 201 mean?",
        "answer": "It means server error.",
        "context": "http_rest.md: 201 Created means a new resource was created.",
        "phrases": "201, Created, new resource",
    },
}


def render(db_path: str) -> None:
    """Render single-example interactive evaluation and dataset evaluation tabs."""
    render_section_header(
        "Run Evaluation",
        "Evaluate single answers with deterministic scorers or execute full test datasets against the mock or configured provider.",
    )

    base_settings = build_runtime_settings(db_path=db_path)
    experiments = _safe_list_experiments(db_path)
    exp_choices = {"None": ""}
    for exp in experiments:
        exp_choices[f"{exp.name} ({exp.experiment_id})"] = exp.experiment_id

    tab_single, tab_dataset = st.tabs(["Single Example Evaluation", "Dataset Evaluation Run"])

    with tab_single:
        _render_single_tab(base_settings, exp_choices, db_path)

    with tab_dataset:
        _render_dataset_tab(base_settings, exp_choices, db_path)


def _render_single_tab(
    base_settings, exp_choices: dict[str, str], db_path: str
) -> None:
    preset_name = st.selectbox(
        "Quick-fill example (optional)",
        options=list(_SAMPLE_ANSWERS.keys()),
        key="eval_single_preset",
    )
    preset = _SAMPLE_ANSWERS[preset_name]

    provider_options = ["mock", "openrouter", "openai_compatible"]
    default_mode = base_settings.resolve_provider_mode()

    with st.form("single_eval_form"):
        col_q, col_mode = st.columns([2, 1])
        with col_q:
            question = st.text_area(
                "Question / Prompt",
                value=preset["question"],
                height=90,
            )
        with col_mode:
            answer_mode_label = st.radio(
                "Model Answer Source",
                options=[
                    "Use provided answer",
                    "Generate via LLMProvider",
                    "Generate via Local RAG",
                ],
            )
            mode_map = {
                "Use provided answer": "provided",
                "Generate via LLMProvider": "generate_provider",
                "Generate via Local RAG": "generate_rag",
            }
            answer_mode = mode_map[answer_mode_label]
            provider_mode = st.selectbox(
                "Provider Mode",
                options=provider_options,
                index=provider_options.index(default_mode),
                help="Mock mode requires zero API keys. OpenRouter uses OPENROUTER_API_KEY and OPENROUTER_MODEL.",
            )
            main_model_input = st.text_input(
                "Model ID (OpenRouter / Provider)",
                value=base_settings.openrouter_model
                if default_mode == "openrouter"
                else base_settings.openrouter_model,
                help="Used when generating via OpenRouter or OpenAI-compatible mode.",
            )

        provided_answer = st.text_area(
            "Model Answer (used when 'Use provided answer' is selected)",
            value=preset["answer"],
            height=90,
        )
        context = st.text_area(
            "Optional Retrieved Context",
            value=preset["context"],
            height=80,
            help="Include filenames like 'http_rest.md' when testing citation checks.",
        )

        scorers = st.multiselect(
            "Deterministic Scorers",
            options=available_scorers(),
            default=["required_facts"],
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            phrases_raw = st.text_input(
                "Required Facts / Phrases (comma-separated, for 'required_facts')",
                value=preset["phrases"],
            )
            expected_answer = st.text_input(
                "Expected Exact Answer (for 'exact_match')",
                value="",
            )
        with col_c2:
            json_schema_text = st.text_input(
                "Expected JSON Schema object (for 'json_schema')",
                value='{"type": "object", "required": ["status", "meaning"]}',
            )
            expected_tool = st.text_input(
                "Expected Tool Name (for 'tool_usage', e.g. calculator)",
                value="",
            )

        col_j1, col_j2 = st.columns(2)
        with col_j1:
            run_judge = st.checkbox(
                "Also evaluate with LLM-as-a-Judge",
                value=False,
                help="Runs MockJudge in mock mode or OPENROUTER_JUDGE_MODEL in openrouter mode.",
            )
        with col_j2:
            judge_model_input = st.text_input(
                "Judge Model ID (for OpenRouter)",
                value=base_settings.openrouter_judge_model,
            )

        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            allow_no_context = st.checkbox("Expect no-context abstention (citation scorer)", value=False)
        with col_p2:
            persist_run = st.checkbox("Persist run to SQLite", value=True, key="single_eval_persist")
        with col_p3:
            exp_label = st.selectbox("Experiment", options=list(exp_choices.keys()), key="single_eval_exp")

        submitted = st.form_submit_button("Run Single Evaluation", type="primary")

    if provider_mode == "openrouter" and not base_settings.has_openrouter_api_key():
        st.warning(
            "OpenRouter mode selected, but `OPENROUTER_API_KEY` is missing in environment/.env. "
            "Mock fallback will NOT occur on failure; set `OPENROUTER_API_KEY` or switch to `mock`."
        )
    elif provider_mode == "openai_compatible" and not base_settings.has_api_key():
        st.warning(
            "OpenAI-compatible mode is selected, but `LLM_API_KEY` is not configured in environment/.env."
        )

    if submitted:
        phrases = [p.strip() for p in phrases_raw.split(",") if p.strip()]
        with st.spinner("Running evaluation..."):
            try:
                report = run_interactive_evaluation(
                    question=question,
                    selected_scorers=scorers,
                    answer_mode=answer_mode,  # type: ignore[arg-type]
                    provided_answer=provided_answer,
                    context=context,
                    expected_answer=expected_answer,
                    expected_phrases=phrases,
                    json_schema_text=json_schema_text,
                    expected_tool=expected_tool,
                    allow_no_context=allow_no_context,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    model_name=main_model_input if provider_mode != "mock" else None,
                    run_judge=run_judge,
                    judge_model_name=judge_model_input if provider_mode != "mock" else None,
                    persist=persist_run,
                    experiment_id=exp_choices[exp_label] or None,
                    db_path=db_path,
                )
            except (
                ValueError,
                ProviderError,
                DocumentLoadError,
                StorageError,
            ) as exc:
                st.error(f"Evaluation failed: {exc}")
                return

        render_provider_mode_banner(
            provider=report.provider,
            model=report.model,
            is_mock=report.is_mock,
            extra_label=f"Run ID: {report.run_id}" + (" | Persisted to SQLite" if report.persisted else ""),
        )
        cost_display = f"${report.cost_usd:.6f}" if report.cost_usd is not None else "N/A"
        render_kpi_row(
            [
                {"label": "Outcome", "value": "PASS" if report.overall_passed else "FAIL"},
                {"label": "Average Score", "value": f"{report.average_score:.2f}"},
                {"label": "Latency", "value": f"{report.latency_ms:.3f} ms"},
                {"label": "Prompt / Compl. Tokens", "value": f"{report.prompt_tokens or 'N/A'} / {report.completion_tokens or 'N/A'}"},
                {"label": "Total Tokens", "value": str(report.total_tokens) if report.total_tokens is not None else "N/A"},
                {"label": "Cost (USD)", "value": cost_display},
            ]
        )
        st.markdown("**Input Question:**")
        st.write(report.question)
        st.markdown("**Model Response:**")
        st.code(report.answer, language="text")

        st.markdown("**Deterministic Scorer Results:**")
        scorer_rows = [
            {
                "scorer_name": sr.scorer_name,
                "passed": sr.passed,
                "score": sr.score,
                "explanation": sr.explanation,
                "details": str(sr.details),
            }
            for sr in report.scorer_results
        ]
        st.dataframe(
            pd.DataFrame(scorer_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "scorer_name": st.column_config.TextColumn("Scorer"),
                "passed": st.column_config.CheckboxColumn("Passed"),
                "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
                "explanation": st.column_config.TextColumn("Explanation", width="large"),
            },
        )

        if report.judge_outcome is not None:
            st.markdown("---")
            st.markdown("**Independent LLM-as-a-Judge Results:**")
            jo = report.judge_outcome
            if isinstance(jo, JudgeFailure):
                st.error(f"Judge failed ({jo.error_category}): {jo.error_message}")
            else:
                g_val = (
                    f"{jo.groundedness_score} / 5"
                    if jo.groundedness_status == GroundednessStatus.APPLICABLE
                    and jo.groundedness_score is not None
                    else "N/A (No Context)"
                )
                j_cost = f"${jo.cost_usd:.6f}" if jo.cost_usd is not None else "N/A"
                render_kpi_row(
                    [
                        {"label": "Judge Model", "value": jo.judge_model},
                        {"label": "Relevance", "value": f"{jo.relevance_score} / 5"},
                        {"label": "Groundedness", "value": g_val},
                        {"label": "Completeness", "value": f"{jo.completeness_score} / 5"},
                        {"label": "Judge Cost", "value": j_cost},
                    ]
                )
                st.write(jo.overall_summary)


def _render_dataset_tab(
    base_settings, exp_choices: dict[str, str], db_path: str
) -> None:
    dataset_files = discover_dataset_files("eval")
    if not dataset_files:
        st.warning("No evaluation dataset files found in `data/datasets/`.")
        return

    provider_options = ["mock", "openrouter", "openai_compatible"]
    default_mode = base_settings.resolve_provider_mode()

    with st.form("dataset_eval_form"):
        col_d, col_p = st.columns(2)
        with col_d:
            selected_ds = st.selectbox(
                "Evaluation Dataset",
                options=dataset_files,
                format_func=lambda p: p.name,
            )
            run_name = st.text_input("Optional Run Name", value="")
        with col_p:
            provider_mode = st.selectbox(
                "Provider Mode",
                options=provider_options,
                index=provider_options.index(default_mode),
                key="ds_eval_provider",
            )
            model_override = st.text_input(
                "Model ID (OpenRouter / Provider)",
                value=base_settings.openrouter_model,
                key="ds_eval_model",
            )
            exp_label = st.selectbox("Experiment", options=list(exp_choices.keys()), key="ds_eval_exp")

        try:
            case_count = count_dataset_cases(selected_ds)
            st.caption(f"Selected dataset contains **{case_count} test cases**.")
        except Exception:
            case_count = None

        col_opt1, col_opt2, col_opt3, col_opt4 = st.columns(4)
        with col_opt1:
            persist_run = st.checkbox("Persist run & per-case results to SQLite", value=True)
        with col_opt2:
            save_files = st.checkbox("Also write JSONL/CSV files to reports/", value=False)
        with col_opt3:
            enable_logprobs = st.checkbox(
                "Request logprobs (if supported)",
                value=False,
                help="Captures token logprobs from real supporting providers for Confidence Calibration.",
            )
        with col_opt4:
            confirm_live = st.checkbox(
                "Confirm real API execution (may consume credits)",
                value=False,
                key="ds_confirm_live",
            )

        submitted = st.form_submit_button("Run Dataset Evaluation", type="primary")

    if submitted:
        if provider_mode != "mock" and not confirm_live:
            st.warning(
                "Please check 'Confirm real API execution' before running multi-case datasets "
                f"({case_count or 'unknown'} examples) against `{provider_mode}`."
            )
            return
        with st.spinner(f"Evaluating dataset {selected_ds.name}..."):
            try:
                summary, stored = run_dataset_evaluation(
                    selected_ds,
                    provider_mode=provider_mode,  # type: ignore[arg-type]
                    model_name=model_override if provider_mode != "mock" else None,
                    persist=persist_run,
                    save_files=save_files,
                    enable_logprobs=enable_logprobs,
                    experiment_id=exp_choices[exp_label] or None,
                    run_name=run_name or None,
                    db_path=db_path,
                )
            except (
                FileNotFoundError,
                DatasetValidationError,
                DocumentLoadError,
                ProviderError,
                StorageError,
            ) as exc:
                st.error(f"Dataset evaluation failed: {exc}")
                return

        render_provider_mode_banner(
            provider=summary.provider,
            model=summary.model,
            is_mock=(summary.provider == "mock"),
            extra_label=f"Run ID: {summary.run_id}" + (" | Saved to SQLite" if stored else ""),
        )
        pass_rate = (
            summary.passed_cases / summary.total_cases * 100.0
            if summary.total_cases
            else 0.0
        )
        render_kpi_row(
            [
                {"label": "Total Cases", "value": summary.total_cases},
                {"label": "Passed / Failed", "value": f"{summary.passed_cases} / {summary.failed_cases}"},
                {"label": "Errored", "value": summary.errored_cases},
                {"label": "Pass Rate", "value": f"{pass_rate:.1f}%"},
                {"label": "Total Tokens", "value": str(summary.total_tokens) if summary.total_tokens is not None else "N/A"},
                {"label": "Total Cost", "value": f"${summary.total_cost_usd:.6f}" if summary.total_cost_usd is not None else "N/A"},
            ]
        )
        st.dataframe(
            pd.DataFrame(build_eval_results_rows(summary.results)),
            width="stretch",
            hide_index=True,
            column_config={
                "test_case_id": st.column_config.TextColumn("Case ID", width="small"),
                "passed": st.column_config.CheckboxColumn("Passed", width="small"),
                "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
                "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.2f"),
                "explanation": st.column_config.TextColumn("Explanation", width="large"),
            },
        )


def _safe_list_experiments(db_path: str):
    try:
        return list_tracked_experiments(db_path=db_path)
    except StorageError:
        return []
