"""Streamlit helpers for local HF model selection (no API keys)."""
from __future__ import annotations

import streamlit as st

from shared.local_llm import DEFAULT_MODEL_KEY, MODEL_CATALOG, load_local_llm


@st.cache_resource(show_spinner="Initializing assistant…")
def cached_local_llm(model_id: str):
    return load_local_llm(model_id)


def admin_model_picker(key: str = "model") -> tuple[str, str]:
    """Model selection for System panel — not shown to end users by default."""
    label = st.selectbox(
        "Language model",
        list(MODEL_CATALOG.keys()),
        index=list(MODEL_CATALOG.keys()).index(DEFAULT_MODEL_KEY),
        key=key,
        help="Fixed in production deployments; exposed here for ops tuning.",
    )
    return label, MODEL_CATALOG[label]


def get_llm(model_id: str):
    return cached_local_llm(model_id)


# Backward compatibility
sidebar_model_picker = admin_model_picker
