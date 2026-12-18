"""Sidebar navigation, database path selector, and compact safe runtime card."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.config import PAGE_NAMES, build_runtime_settings, get_storage_service
from eval_platform.storage import StorageError


def render_sidebar() -> tuple[str, str]:
    """Render primary navigation and runtime configuration; return (selected_page, db_path)."""
    base_settings = build_runtime_settings()
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGE_NAMES[0]
    if "db_path_str" not in st.session_state:
        st.session_state["db_path_str"] = str(base_settings.database_path)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">🛡️ LLM Eval &amp; Safety</div>
                <div class="sidebar-brand-sub">Evaluation, Judge, Safety &amp; Intelligence Suite</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=list(PAGE_NAMES),
            index=list(PAGE_NAMES).index(st.session_state["nav_page"])
            if st.session_state["nav_page"] in PAGE_NAMES
            else 0,
            key="sidebar_nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected_page

        active_settings = build_runtime_settings(db_path=st.session_state["db_path_str"])
        effective_mode = active_settings.resolve_provider_mode()
        mode_labels = {
            "mock": "Mock (Offline)",
            "openrouter": "OpenRouter",
            "openai_compatible": "OpenAI-Compatible",
        }
        mode_label = mode_labels.get(effective_mode, effective_mode)
        key_state = "Configured" if active_settings.has_active_api_key() else "Not set"
        db_ready = "Ready" if Path(st.session_state["db_path_str"]).exists() else "Auto on write"

        st.markdown(
            f"""
            <div class="runtime-status-card">
                <div class="runtime-kv"><span>Mode</span><code>{html.escape(mode_label)}</code></div>
                <div class="runtime-kv"><span>Main Model</span><code title="{html.escape(active_settings.resolve_main_model())}">{html.escape(active_settings.resolve_main_model())}</code></div>
                <div class="runtime-kv"><span>Judge Model</span><code title="{html.escape(active_settings.resolve_judge_model())}">{html.escape(active_settings.resolve_judge_model())}</code></div>
                <div class="runtime-kv"><span>API Key</span><code>{key_state}</code></div>
                <div class="runtime-kv"><span>SQLite DB</span><code>{db_ready}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Storage & Runtime Settings", expanded=False):
            db_input = st.text_input(
                "SQLite Database Path",
                value=st.session_state["db_path_str"],
                help="Path passed to StorageService; uses SQLite without modifying secrets.",
            )
            cleaned_db = db_input.strip() or str(base_settings.database_path)
            st.session_state["db_path_str"] = cleaned_db

            if st.button("Initialize / Verify Schema", width="stretch"):
                try:
                    storage = get_storage_service(db_path=cleaned_db)
                    version = storage.initialize()
                    st.success(f"SQLite ready (schema v{version}).")
                except StorageError as exc:
                    st.error(f"Database init failed: {exc}")

            st.caption(
                f"Prompt version: `{active_settings.prompt_version}` · Secrets stay strictly in `.env`."
            )

    return selected_page, st.session_state["db_path_str"]
