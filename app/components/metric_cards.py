"""Modern dark slate developer-tool theme, KPI cards, and status banners."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

_THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        -webkit-font-smoothing: antialiased;
    }

    code, pre, .mono-text {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    @keyframes evalFadeIn {
        from { opacity: 0.72; transform: translateY(3px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1320px;
        animation: evalFadeIn 180ms ease-out;
    }

    /* Hide default Streamlit header bar chrome cleanly while keeping toggle button usable */
    header[data-testid="stHeader"] {
        background: rgba(11, 15, 23, 0.75);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(31, 41, 55, 0.65);
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #0E131D;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    /* Transform sidebar radio group into sleek full-width nav pills (preserves st.radio widget) */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.28rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        width: 100%;
        padding: 0.52rem 0.78rem;
        border-radius: 8px;
        border: 1px solid transparent;
        background-color: transparent;
        cursor: pointer;
        transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: rgba(59, 130, 246, 0.08);
        border-color: rgba(59, 130, 246, 0.22);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
        display: none;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(59, 130, 246, 0.18) 0%, rgba(59, 130, 246, 0.07) 100%);
        border-color: rgba(59, 130, 246, 0.45);
        box-shadow: inset 3px 0 0 #3B82F6;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
        font-size: 0.9rem;
        font-weight: 500;
        color: #CBD5E1;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #F8FAFC;
        font-weight: 600;
    }

    /* Sidebar status card */
    .sidebar-brand {
        padding-bottom: 0.5rem;
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.01em;
        margin-bottom: 0.18rem;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        line-height: 1.35;
    }
    .runtime-status-card {
        background-color: #131A26;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        margin-top: 0.65rem;
        font-size: 0.79rem;
        line-height: 1.55;
        color: #CBD5E1;
    }
    .runtime-kv {
        display: flex;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.25rem;
    }
    .runtime-kv span:first-child {
        color: #64748B;
    }
    .runtime-kv code {
        color: #E2E8F0;
        background: rgba(148, 163, 184, 0.1);
        padding: 0.05rem 0.35rem;
        border-radius: 4px;
        font-size: 0.74rem;
        max-width: 155px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    /* Header block */
    .page-header-wrap {
        padding-bottom: 0.9rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid #1E293B;
    }
    .section-subtitle {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-top: -0.4rem;
        margin-bottom: 0;
        line-height: 1.5;
    }

    /* Metric KPI cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #131A26 0%, #0F1520 100%);
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
        transition: border-color 160ms ease, transform 160ms ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(59, 130, 246, 0.45);
        transform: translateY(-1px);
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.8rem;
        font-weight: 500;
        letter-spacing: 0.01em;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-size: 1.55rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }

    /* Bordered card wrappers (st.container(border=True)) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #111827;
        border: 1px solid #1E293B !important;
        border-radius: 12px !important;
        padding: 0.2rem 0.25rem;
    }

    /* Segmented sleek tabs */
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 0.95rem;
        color: #94A3B8;
        font-weight: 500;
        font-size: 0.9rem;
        transition: color 150ms ease, background-color 150ms ease;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        color: #E2E8F0;
        background-color: rgba(148, 163, 184, 0.08);
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        color: #F8FAFC;
        font-weight: 600;
        background-color: rgba(59, 130, 246, 0.1);
    }

    /* Buttons */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        border-radius: 8px;
        font-weight: 500;
        transition: transform 120ms ease, box-shadow 150ms ease, border-color 150ms ease;
    }
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.28);
    }

    /* Expanders & Forms */
    div[data-testid="stForm"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
    }
    div[data-testid="stExpander"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
    }

    /* Status badges */
    .eval-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        border: 1px solid transparent;
        margin-bottom: 0.5rem;
    }
    .badge-mock {
        background-color: rgba(59, 130, 246, 0.14);
        color: #93C5FD;
        border-color: rgba(59, 130, 246, 0.35);
    }
    .badge-real {
        background-color: rgba(34, 197, 94, 0.14);
        color: #86EFAC;
        border-color: rgba(34, 197, 94, 0.38);
    }
    .badge-warn {
        background-color: rgba(245, 158, 11, 0.14);
        color: #FCD34D;
        border-color: rgba(245, 158, 11, 0.38);
    }
</style>
"""


def inject_dashboard_theme() -> None:
    """Apply cohesive dark slate developer-tool CSS styling."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str) -> None:
    """Render consistent page title and crisp descriptive subtitle."""
    st.title(title)
    st.markdown(
        f'<div class="page-header-wrap"><p class="section-subtitle">{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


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
    """Render a crisp pill badge distinguishing deterministic mock results from live API calls."""
    if is_mock:
        text = f"MOCK MODE · {provider} ({model})"
        css = "badge-mock"
    else:
        text = f"CONFIGURED PROVIDER · {provider} ({model})"
        css = "badge-real"
    if extra_label:
        text = f"{text} · {extra_label}"
    st.markdown(f'<span class="eval-badge {css}">{html.escape(text)}</span>', unsafe_allow_html=True)


def render_empty_state(title: str, guidance: str) -> None:
    """Render a helpful empty state when SQLite tables or filters return no records."""
    st.info(f"**{title}** — {guidance}")
