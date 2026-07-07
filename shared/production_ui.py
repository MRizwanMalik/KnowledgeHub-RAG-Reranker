"""
Production-grade Streamlit shell shared across portfolio apps.

End-user UI: clean product header, chat-first layout, citations — no ML jargon.
Engineering controls live in a collapsed sidebar "System" panel.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import streamlit as st

_PRODUCTION_CSS = """
<style>
    /* App chrome */
    .prod-header { margin-bottom: 1.25rem; }
    .prod-header h1 { font-size: 1.65rem; font-weight: 650; margin-bottom: 0.25rem; color: #0f172a; }
    .prod-header p { color: #475569; font-size: 1rem; margin: 0; }
    .prod-badge {
        display: inline-block; background: #ecfdf5; color: #047857;
        font-size: 0.72rem; font-weight: 600; padding: 0.15rem 0.55rem;
        border-radius: 999px; margin-left: 0.5rem; vertical-align: middle;
        border: 1px solid #a7f3d0;
    }
    .prod-sidebar-brand {
        font-size: 1.05rem; font-weight: 650; color: #0f172a;
        padding-bottom: 0.75rem; margin-bottom: 0.5rem;
        border-bottom: 1px solid #e2e8f0;
    }
    .prod-footer {
        margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #e2e8f0;
        color: #94a3b8; font-size: 0.78rem; text-align: center;
    }
    .prod-citation {
        background: #f8fafc; border-left: 3px solid #2563eb;
        padding: 0.5rem 0.75rem; margin: 0.35rem 0; border-radius: 0 6px 6px 0;
        font-size: 0.88rem; color: #334155;
    }
    /* Reduce Streamlit chrome noise */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: rgba(255,255,255,0.92);}
    div[data-testid="stSidebar"] {border-right: 1px solid #e2e8f0;}
    .stChatMessage {border-radius: 12px;}
</style>
"""


def configure_page(
    page_title: str,
    *,
    icon: str = "⚡",
    layout: str = "wide",
) -> None:
    st.set_page_config(page_title=page_title, page_icon=icon, layout=layout, initial_sidebar_state="expanded")
    if not st.session_state.get("_prod_css"):
        st.markdown(_PRODUCTION_CSS, unsafe_allow_html=True)
        st.session_state._prod_css = True


def app_header(*, product: str, title: str, subtitle: str, version: str = "v1.0") -> None:
    st.markdown(
        f'<div class="prod-header">'
        f'<h1>{title}<span class="prod-badge">{product} · {version}</span></h1>'
        f"<p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def sidebar_brand(product: str, tagline: str = "") -> None:
    st.sidebar.markdown(f'<div class="prod-sidebar-brand">{product}</div>', unsafe_allow_html=True)
    if tagline:
        st.sidebar.caption(tagline)


@contextmanager
def admin_panel(label: str = "System") -> Iterator[None]:
    """Collapsed engineering / ops controls."""
    with st.sidebar.expander(label, expanded=False):
        yield


def render_citations(sources: list[str], *, title: str = "Sources") -> None:
    """User-facing reference list — no scores or raw dumps."""
    if not sources:
        return
    with st.expander(title, expanded=False):
        for i, src in enumerate(sources[:6], 1):
            text = src.strip().replace("\n", " ")
            if len(text) > 320:
                text = text[:320] + "…"
            st.markdown(f'<div class="prod-citation"><b>{i}.</b> {text}</div>', unsafe_allow_html=True)


def render_admin_sources(sources: list[dict[str, Any]]) -> None:
    for i, src in enumerate(sources, 1):
        score = src.get("score")
        prefix = f"**{score:.3f}** · " if score is not None else ""
        st.markdown(f"{i}. {prefix}{src.get('type', 'chunk')} — {src.get('snippet', '')[:500]}…")


@contextmanager
def loading(message: str = "Working…"):
    t0 = time.perf_counter()
    with st.spinner(message):
        yield
    ms = (time.perf_counter() - t0) * 1000
    st.session_state["_last_latency_ms"] = ms


def app_footer(product: str, *, version: str = "1.0.0", env: str = "Production") -> None:
    lat = st.session_state.get("_last_latency_ms")
    extra = f" · {lat:.0f} ms" if lat else ""
    st.markdown(
        f'<div class="prod-footer">{product} {version} · {env}{extra}</div>',
        unsafe_allow_html=True,
    )


def status_row(items: list[tuple[str, str]]) -> None:
    """Compact status chips e.g. ('Index', '265 docs')."""
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)
