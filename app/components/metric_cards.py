"""Consistent dark developer-tool theme, KPI cards, and status banners."""

from __future__ import annotations

from typing import Any

import streamlit as st

_THEME_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #2A313C;
        border-radius: 8px;
        padding: 0.9rem 1.05rem;
    }
    div[data-testid="stMetricLabel"] {
        color: #9CA3AF;
        font-size: 0.82rem;
        font-weight: 500;
    }
    div[data-testid="stMetricValue"] {
        color: #F3F4F6;
        font-size: 1.55rem;
        font-weight: 600;
    }
    .eval-badge {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        border: 1px solid transparent;
    }
    .badge-mock {
        background-color: rgba(79, 142, 247, 0.14);
        color: #7CB3FF;
        border-color: rgba(79, 142, 247, 0.35);
    }
    .badge-real {
        background-color: rgba(46, 160, 67, 0.15);
        color: #56D364;
        border-color: rgba(46, 160, 67, 0.4);
    }
    .badge-warn {
        background-color: rgba(210, 153, 34, 0.15);
        color: #E3B341;
        border-color: rgba(210, 153, 34, 0.4);
    }
    .section-subtitle {
        color: #9CA3AF;
        font-size: 0.94rem;
        margin-top: -0.45rem;
        margin-bottom: 1.15rem;
    }
</style>
"""


def inject_dashboard_theme() -> None:
    """Apply subtle, restrained CSS styling for a clean developer-tool layout."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str) -> None:
    """Render consistent page title and concise descriptive subtitle."""
    st.title(title)
    st.markdown(f'<p class="section-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def render_kpi_row(items: list[dict[str, Any]]) -> None:
    """Render a horizontal row of clean KPI metric cards."""
    if not items:
        return
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            st.metric(
                label=item["label"],
                value=item["value"],
                delta=item.get("delta"),
                help=item.get("help"),
            )


def render_provider_mode_banner(
    *,
    provider: str,
    model: str,
    is_mock: bool,
    extra_label: str | None = None,
) -> None:
    """Render a crisp badge distinguishing deterministic mock results from live API calls."""
    if is_mock:
        text = f"MOCK MODE — {provider} ({model})"
        css = "badge-mock"
    else:
        text = f"CONFIGURED PROVIDER — {provider} ({model})"
        css = "badge-real"
    if extra_label:
        text = f"{text} | {extra_label}"
    st.markdown(f'<span class="eval-badge {css}">{text}</span>', unsafe_allow_html=True)


def render_empty_state(title: str, guidance: str) -> None:
    """Render a helpful empty state when SQLite tables or filters return no records."""
    st.info(f"**{title}** — {guidance}")
