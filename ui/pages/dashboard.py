from __future__ import annotations

import html

import streamlit as st

from ui import theme
from ui.services import get_mapper, load_all


def _agent_card(title: str, subtitle: str, color: str, loaded, details: list[str]) -> None:
    agent, error = loaded
    status = theme.pill("Loaded", "ok") if agent is not None else theme.pill("Unavailable", "bad")
    body = "".join(f"<li>{html.escape(d)}</li>" for d in details)
    err = f'<p style="color:#991B1B;font-size:.85rem">{html.escape(error)}</p>' if error else ""
    st.markdown(
        f'<div class="sr-card" style="border-top:4px solid {color}"><h4>{html.escape(title)}</h4>'
        f'<div class="sub">{html.escape(subtitle)}</div>{status}<ul>{body}</ul>{err}</div>',
        unsafe_allow_html=True,
    )


def render() -> None:
    theme.page_header("Smart Retail Checkout", "Three trained agents working together on one checkout.")
    agents = load_all()

    cnn, lstm, lr = (agents[k][0] for k in ("cnn", "lstm", "lr"))
    c1, c2, c3 = st.columns(3)
    with c1:
        _agent_card("Agent 1 - CNN", "Product recognition (PyTorch)", theme.CNN_COLOR, agents["cnn"], [
            "Architecture: RetailCNN", "Input: cropped product image, 128 x 128",
            f"Classes: {len(cnn.class_names)}" if cnn else "Classes: n/a",
            f"Low-confidence threshold: {cnn.threshold:.2f}" if cnn else "Threshold: n/a"])
    with c2:
        _agent_card("Agent 2 - LSTM", "Basket analysis (TensorFlow / Keras)", theme.LSTM_COLOR, agents["lstm"], [
            f"Input sequence length: {lstm.max_length}" if lstm else "Input length: n/a",
            f"Output vocabulary: {lstm.vocab_size} tokens" if lstm else "Vocabulary: n/a",
            f"Aisle categories: {len(lstm.aisle_names)}" if lstm else "Aisles: n/a",
            "Next-aisle prediction + anomaly score"])
    with c3:
        _agent_card("Agent 3 - Logistic Regression", "Checkout decision (scikit-learn)", theme.LR_COLOR, agents["lr"], [
            "StandardScaler + balanced LogisticRegression", "5 input features",
            "Output: APPROVE / FLAG FOR REVIEW", "Trained on synthetic labels"])

    st.write("")
    state = st.session_state
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Product images", len(state["cnn_results"]))
    m2.metric("Basket aisle IDs", len(state["basket"]["ids"]) if state["basket"] else 0)
    last = state["checkout"]
    m3.metric("Last decision", last["decision"]["decision"] if last else "-")
    m4.metric("Flag probability", f"{last['decision']['flag_probability']:.1%}" if last else "-")

    st.subheader("How it works")
    st.markdown(
        f'<div class="sr-flow">'
        f'<div class="sr-step" style="background:{theme.CNN_COLOR}"><b>1 · Recognise products</b>'
        f"CNN classifies each cropped product image and reports its confidence.</div>"
        f'<div class="sr-step" style="background:{theme.LSTM_COLOR}"><b>2 · Analyse the basket</b>'
        f"LSTM scores how predictable the aisle sequence is (anomaly score).</div>"
        f'<div class="sr-step" style="background:{theme.LR_COLOR}"><b>3 · Decide</b>'
        f"Logistic regression combines 5 features into APPROVE or FLAG FOR REVIEW.</div></div>",
        unsafe_allow_html=True)
    st.write("")
    theme.notice("Prototype limits: product images and aisle IDs are entered separately (the CNN's 5 RPC "
                 "categories and the LSTM's 134 Instacart aisles have no shared ID mapping), and the checkout "
                 "decision model was trained on synthetic labels.")
    if get_mapper().available:
        st.success("A product-to-aisle mapping file was found and can be used on the Basket Analysis page.")
