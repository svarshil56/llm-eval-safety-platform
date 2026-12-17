"""Sidebar navigation, database path selector, and safe runtime summary."""

from __future__ import annotations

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
        st.markdown("### LLM Eval & Safety Platform")
        st.caption("Evaluation, LLM-as-a-Judge, Adversarial Safety & Experiment Tracking")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=list(PAGE_NAMES),
            index=list(PAGE_NAMES).index(st.session_state["nav_page"])
            if st.session_state["nav_page"] in PAGE_NAMES
            else 0,
            key="sidebar_nav_radio",
        )
        st.session_state["nav_page"] = selected_page

        st.divider()
        st.markdown("#### Storage & Runtime")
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

        active_settings = build_runtime_settings(db_path=cleaned_db)
        effective_mode = active_settings.resolve_provider_mode()
        mode_labels = {
            "mock": "Mock (Offline)",
            "openrouter": "OpenRouter",
            "openai_compatible": "OpenAI-Compatible",
        }
        mode_label = mode_labels.get(effective_mode, effective_mode)
        st.markdown(
            f"**Default Provider:** `{mode_label}`  \n"
            f"**Main Model:** `{active_settings.resolve_main_model()}`  \n"
            f"**Judge Model:** `{active_settings.resolve_judge_model()}`  \n"
            f"**Prompt Version:** `{active_settings.prompt_version}`  \n"
            f"**Active Key Set:** `{'Yes' if active_settings.has_active_api_key() else 'No'}`  \n"
            f"**DB Exists:** `{'Yes' if Path(cleaned_db).exists() else 'No (auto-created on write)'}`"
        )
        st.caption(
            "Secrets are read solely from environment/.env and are never displayed or saved in SQLite."
        )

    return selected_page, cleaned_db
