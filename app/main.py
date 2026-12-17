"""Streamlit entry point for the LLM Evaluation & Safety Testing Platform."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _candidate in (str(ROOT_DIR), str(SRC_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

import streamlit as st  # noqa: E402

from app.components import inject_dashboard_theme, render_sidebar  # noqa: E402
from app.pages import (
    evaluation,
    experiments,
    intelligence,
    judge,
    overview,
    reports,
    safety,
)  # noqa: E402


def main() -> None:
    """Configure Streamlit app layout, sidebar navigation, and active page dispatch."""
    st.set_page_config(
        page_title="LLM Eval & Safety Platform",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dashboard_theme()
    selected_page, db_path = render_sidebar()

    page_dispatch = {
        "Overview": overview.render,
        "Run Evaluation": evaluation.render,
        "LLM-as-a-Judge": judge.render,
        "AI Safety Testing": safety.render,
        "Experiments & History": experiments.render,
        "Evaluation Intelligence": intelligence.render,
        "Reports": reports.render,
    }
    renderer = page_dispatch.get(selected_page, overview.render)
    renderer(db_path)


if __name__ == "__main__":
    main()
