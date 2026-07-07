"""
Modern AI chat shell — ChatGPT / Claude inspired layout for Streamlit.
"""
from __future__ import annotations

import streamlit as st

CHAT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden;}
header[data-testid="stHeader"] {display: none;}

.block-container {
    padding-top: 1rem !important;
    max-width: 52rem !important;
    margin: 0 auto !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #171717 !important;
    border-right: 1px solid #2a2a2a;
}
section[data-testid="stSidebar"] * {
    color: #ececec !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    border: 1px solid #404040 !important;
    color: #ececec !important;
    border-radius: 8px !important;
    width: 100%;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #2a2a2a !important;
}

.chat-brand {
    font-size: 1.1rem;
    font-weight: 600;
    color: #ececec;
    padding: 0.5rem 0 1rem;
    border-bottom: 1px solid #333;
    margin-bottom: 1rem;
}
.chat-brand span { color: #10a37f; }

/* Welcome hero */
.chat-hero {
    text-align: center;
    padding: 3rem 1rem 2rem;
}
.chat-hero h1 {
    font-size: 1.75rem;
    font-weight: 600;
    color: #0f172a;
    margin-bottom: 0.5rem;
}
.chat-hero p {
    color: #64748b;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

/* Suggestion chips */
.chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; justify-content: center; margin-bottom: 1rem; }
.stButton > button[kind="secondary"] {
    border-radius: 20px !important;
    border: 1px solid #e2e8f0 !important;
    background: #f8fafc !important;
    color: #334155 !important;
    font-size: 0.85rem !important;
    padding: 0.4rem 1rem !important;
}
.stButton > button[kind="secondary"]:hover {
    background: #f1f5f9 !important;
    border-color: #cbd5e1 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.75rem 0 !important;
}
[data-testid="stChatMessage"][data-testid*="user"] {
    background: #f4f4f5 !important;
    border-radius: 16px !important;
    padding: 0.85rem 1.1rem !important;
    margin: 0.25rem 0 !important;
}
[data-testid="stChatMessage"] p { line-height: 1.65; color: #1e293b; }

/* Chat input pinned */
[data-testid="stChatInput"] {
    border-top: 1px solid #e2e8f0;
    padding-top: 0.75rem;
}
[data-testid="stChatInput"] textarea {
    border-radius: 24px !important;
    border: 1px solid #d1d5db !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06) !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #10a37f !important;
    box-shadow: 0 0 0 2px rgba(16,163,127,0.15) !important;
}

.disclaimer-bar {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-radius: 10px;
    padding: 0.6rem 1rem;
    font-size: 0.8rem;
    color: #92400e;
    margin-bottom: 1rem;
    text-align: center;
}

.source-pill {
    display: inline-block;
    background: #eff6ff;
    color: #1d4ed8;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    margin: 0.15rem 0.25rem 0.15rem 0;
}

.alert-box {
    background: #fef2f2;
    border-left: 3px solid #ef4444;
    padding: 0.65rem 1rem;
    border-radius: 0 8px 8px 0;
    margin: 0.5rem 0;
    font-size: 0.88rem;
    color: #991b1b;
}
</style>
"""


def setup_chat_page(title: str, *, icon: str = "💬", sidebar_dark: bool = True) -> None:
    st.set_page_config(page_title=title, page_icon=icon, layout="centered", initial_sidebar_state="expanded")
    if not st.session_state.get("_chat_css"):
        st.markdown(CHAT_CSS, unsafe_allow_html=True)
        st.session_state._chat_css = True


def chat_sidebar(*, brand: str, accent: str = "Guide", on_new_chat: str = "messages") -> None:
    st.sidebar.markdown(f'<div class="chat-brand">{brand} <span>{accent}</span></div>', unsafe_allow_html=True)
    if st.sidebar.button("＋  New chat", use_container_width=True):
        st.session_state[on_new_chat] = []
        st.session_state.pop("_pending_prompt", None)
        st.rerun()
    st.sidebar.markdown("---")
    st.sidebar.caption("Conversations are stored in this session only.")


def chat_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="chat-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def disclaimer_bar(text: str) -> None:
    st.markdown(f'<div class="disclaimer-bar">{text}</div>', unsafe_allow_html=True)


def suggestion_chips(labels: list[str], *, key_prefix: str = "chip") -> str | None:
    """Render clickable suggestion chips; returns selected label or None."""
    cols = st.columns(min(len(labels), 2))
    for i, label in enumerate(labels):
        if cols[i % len(cols)].button(label, key=f"{key_prefix}_{i}", use_container_width=True):
            return label
    return None


def render_assistant_message(content: str, *, sources: list[str] | None = None, alerts: list[str] | None = None) -> None:
    with st.chat_message("assistant", avatar="🩺"):
        for alert in alerts or []:
            st.markdown(f'<div class="alert-box">⚠️ {alert}</div>', unsafe_allow_html=True)
        st.markdown(content)
        if sources:
            pills = " ".join(f'<span class="source-pill">{s[:40]}</span>' for s in sources[:4])
            st.markdown(f'<div style="margin-top:0.6rem">{pills}</div>', unsafe_allow_html=True)


def render_user_message(content: str) -> None:
    with st.chat_message("user", avatar="👤"):
        st.markdown(content)
