"""Shared Streamlit UI helpers for portfolio-grade demos."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any

import streamlit as st


def portfolio_header(title: str, subtitle: str, *, sources: list[str] | None = None) -> None:
    st.title(title)
    st.markdown(subtitle)
    if sources:
        badges = " · ".join(f"`{s}`" for s in sources)
        st.caption(f"**Data sources:** {badges}")


def render_metrics_row(items: list[tuple[str, Any, str | None]]) -> None:
    """Each item: (label, value, delta_or_help)."""
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        col.metric(label, value, delta=delta)


def render_source_panel(sources: list[dict[str, str]]) -> None:
    """sources: list of {type, snippet, score?}."""
    if not sources:
        st.info("No sources retrieved.")
        return
    for i, src in enumerate(sources, 1):
        score = src.get("score")
        prefix = f"**{score:.3f}** — " if score is not None else ""
        st.markdown(f"{i}. {prefix}*{src.get('type', 'source')}* — {src.get('snippet', '')[:400]}…")


@contextmanager
def track_latency(label: str = "Response time"):
    t0 = time.perf_counter()
    yield
    elapsed_ms = (time.perf_counter() - t0) * 1000
    st.caption(f"⏱ {label}: **{elapsed_ms:.0f} ms**")


def score_comparison_chart(bi_scores: list[float], ce_scores: list[float], labels: list[str]) -> None:
    import pandas as pd

    if not bi_scores or not ce_scores:
        return
    n = min(len(bi_scores), len(ce_scores), len(labels), 8)
    df = pd.DataFrame(
        {
            "chunk": [f"#{i+1}" for i in range(n)],
            "bi_encoder": bi_scores[:n],
            "cross_encoder": ce_scores[:n],
        }
    ).set_index("chunk")
    st.subheader("Retrieval score comparison")
    st.bar_chart(df)
    with st.expander("Chunk labels"):
        for i in range(n):
            st.markdown(f"**#{i+1}** — {labels[i][:120]}…")
