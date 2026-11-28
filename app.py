"""Smart Retail multi-agent checkout - run with:  streamlit run app.py"""
# agents/__init__ imports torch first; keep the agents import ahead of TensorFlow use.
import agents  # noqa: F401  isort:skip

import streamlit as st

import config
from ui import theme
from ui.pages import about, basket, checkout, dashboard, recognition
from ui.services import load_all
from ui.state import init_state

st.set_page_config(page_title=config.APP_TITLE, page_icon="🛒", layout="wide")
theme.inject_css()
init_state()

pages = [
    st.Page(dashboard.render, title="Dashboard", icon="🏠", default=True),
    st.Page(recognition.render, title="Product Recognition", icon="📷", url_path="recognition"),
    st.Page(basket.render, title="Basket Analysis", icon="🧺", url_path="basket"),
    st.Page(checkout.render, title="Checkout Decision", icon="✅", url_path="checkout"),
    st.Page(about.render, title="About & Limitations", icon="ℹ️", url_path="about"),
]
current = st.navigation(pages)

with st.sidebar:
    st.markdown("### 🛒 Smart Retail")
    st.caption("Multi-agent checkout prototype")
    st.divider()
    st.markdown("**Agent status**")
    status = load_all()
    for label, key in (("CNN · products", "cnn"), ("LSTM · basket", "lstm"), ("Logistic Reg. · decision", "lr")):
        st.markdown(f"{'🟢' if status[key][0] is not None else '🔴'} {label}")
    st.divider()
    st.caption("Decision model trained on synthetic labels. Not a validated fraud detector.")

current.run()
