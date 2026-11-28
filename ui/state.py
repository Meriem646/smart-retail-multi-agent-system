"""Session-state helpers (results survive page navigation)."""
from __future__ import annotations

import streamlit as st

_DEFAULTS = {
    "images": [],            # [{"name", "bytes"}]
    "cnn_results": [],       # CNNAgent.predict() output, aligned with images
    "cnn_errors": [],        # per-file validation messages
    "cnn_signature": None,   # (name, size) tuple of the last processed upload
    "uploader_key": 0,       # bumped to clear the file uploader
    "basket": None,          # {"ids", "next_aisles", "anomaly"}
    "checkout": None,        # run_checkout() output
}


def init_state() -> None:
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(value) if isinstance(value, list) else value


def invalidate_checkout() -> None:
    st.session_state["checkout"] = None


def clear_images() -> None:
    st.session_state.update(images=[], cnn_results=[], cnn_errors=[], cnn_signature=None,
                            uploader_key=st.session_state["uploader_key"] + 1)
    invalidate_checkout()
