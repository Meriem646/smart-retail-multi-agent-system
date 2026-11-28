from __future__ import annotations

import pandas as pd
import streamlit as st

from agents import InputValidationError
from agents.lstm_agent import parse_aisle_text
from ui import charts, theme
from ui.services import get_mapper, load_lstm
from ui.state import invalidate_checkout

# Example baskets use the LSTM's OWN aisle IDs (Instacart: 24 fresh fruits, 83 fresh vegetables,
# 123 packaged vegetables fruits, 120 yogurt, 84 milk). They are NOT a product-to-aisle mapping.
PRESETS = {
    "Typical grocery basket": "24, 83, 123, 120, 84",
    "Arbitrary sequence": "1, 2, 3, 4, 5",
}


def _set_text(value: str) -> None:
    st.session_state["basket_text"] = value


def _analyse(ids: list[int], lstm) -> None:
    ids = lstm.validate_basket(ids)
    with st.spinner("Running the LSTM..."):
        st.session_state["basket"] = {"ids": ids, "next_aisles": lstm.predict_next_aisles(ids),
                                      "anomaly": lstm.anomaly(ids)}
    invalidate_checkout()


def render() -> None:
    theme.page_header("Basket Analysis", "Agent 2 - LSTM predicts the next aisle and scores how unusual the sequence is.")
    lstm, error = load_lstm()
    if lstm is None:
        st.error(f"The LSTM agent could not be loaded: {error}")
        return

    st.caption("Order matters: enter aisle IDs in the order the items were scanned. Aisle IDs are entered "
               "separately from the images because the CNN's product categories have no mapping to these aisles.")
    st.session_state.setdefault("basket_text", "")

    mode = st.radio("Input method", ["Type aisle IDs", "Pick aisles by name"], horizontal=True)
    ids: list[int] | None = None
    if mode == "Type aisle IDs":
        st.text_area("Aisle IDs (comma, space or newline separated)", key="basket_text", height=90,
                     placeholder="e.g. 24, 83, 123, 120, 84")
        cols = st.columns(len(PRESETS) + 1)
        for col, (label, value) in zip(cols, PRESETS.items()):
            col.button(f"Example: {label}", on_click=_set_text, args=(value,), width="stretch")
        text = st.session_state["basket_text"]
        try:
            ids = parse_aisle_text(text) if text.strip() else None
        except InputValidationError as exc:
            st.error(str(exc))
    else:
        options = {f"{i} · {n}": i for i, n in sorted(lstm.aisle_names.items(), key=lambda kv: kv[1])}
        picked = st.multiselect("Aisles in scan order", list(options))
        ids = [options[p] for p in picked] or None
        st.caption("A multiselect cannot repeat an aisle; use the typed input for repeated aisles.")

    mapper = get_mapper()
    if mapper.available and st.session_state["cnn_results"]:
        if st.button("Fill from recognised products (uses your mapping file)"):
            try:
                _set_text(", ".join(map(str, mapper.aisle_ids_for(st.session_state["cnn_results"]))))
                st.rerun()
            except InputValidationError as exc:
                st.error(str(exc))

    with st.expander("Aisle reference (ID -> name)"):
        st.dataframe(pd.DataFrame({"aisle_id": list(lstm.aisle_names), "aisle": list(lstm.aisle_names.values())}),
                     hide_index=True, width="stretch", height=260)

    if st.button("Analyse basket", type="primary", disabled=ids is None):
        try:
            _analyse(ids, lstm)
        except InputValidationError as exc:
            st.error(str(exc))

    basket = st.session_state["basket"]
    if not basket:
        st.info("Enter a basket and press **Analyse basket**.")
        return

    an = basket["anomaly"]
    st.divider()
    st.markdown("**Results for aisle IDs:** " + ", ".join(map(str, basket["ids"])))
    a, b, c = st.columns(3)
    a.metric("Anomaly score", f"{an['score']:.3f}", help="Mean negative log-likelihood of the basket under the LSTM.")
    b.metric("Basket size", len(basket["ids"]))
    c.metric("Aisles scored", an["scored_count"])
    if an["truncated"]:
        st.info(f"Only the first {lstm.max_length} aisles are scored (the LSTM's training truncation rule).")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.next_aisle_chart(basket["next_aisles"]), width="stretch")
    with right:
        st.plotly_chart(charts.surprisal_chart(an), width="stretch")
    st.caption(f"Lower anomaly score = the LSTM found the sequence more predictable. A model guessing uniformly "
               f"among {len(lstm.aisle_names)} aisles would score about {an['uniform_reference']:.2f}. "
               "There is no validated 'normal vs abnormal' cut-off for this score.")
    with st.expander("Per-aisle details"):
        st.dataframe(pd.DataFrame(an["per_position"]), hide_index=True, width="stretch")
