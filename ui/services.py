"""Cached model loading.  A missing/broken model never crashes the app: each
loader returns ``(agent, error_message)`` so pages can degrade gracefully."""
from __future__ import annotations

import streamlit as st

import config
from agents import CNNAgent, LRAgent, LSTMAgent
from core.mapping import load_mapper


@st.cache_resource(show_spinner="Loading CNN agent...")
def load_cnn():
    try:
        return CNNAgent.load(config.CNN_PATH), None
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        return None, str(exc)


@st.cache_resource(show_spinner="Loading LSTM agent...")
def load_lstm():
    try:
        return LSTMAgent.load(config.LSTM_PATH, config.LSTM_PREPROCESSING_PATH), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


@st.cache_resource(show_spinner="Loading Logistic Regression agent...")
def load_lr():
    try:
        return LRAgent.load(config.LR_PATH), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


def load_all():
    """Load in this order: CNN (torch) before LSTM (TensorFlow)."""
    return {"cnn": load_cnn(), "lstm": load_lstm(), "lr": load_lr()}


@st.cache_resource
def get_mapper():
    lstm, _ = load_lstm()
    if lstm is None:
        return load_mapper(config.MAPPING_CSV, set())
    try:
        return load_mapper(config.MAPPING_CSV, set(lstm.aisle_names))
    except Exception:  # noqa: BLE001 - invalid mapping file: behave as "no mapping"
        return load_mapper(config.MAPPING_CSV.with_suffix(".invalid"), set())
