from __future__ import annotations

import pandas as pd
import streamlit as st

from agents import AgentError
from agents.lr_agent import FEATURE_LABELS
from core import build_json_report, build_markdown_report, run_checkout
from core.pipeline import SYNTHETIC_NOTICE
from ui import charts, theme
from ui.services import load_cnn, load_lr, load_lstm
from ui.state import invalidate_checkout


def render() -> None:
    theme.page_header("Checkout Decision", "Agent 3 - logistic regression combines the CNN and LSTM signals.")
    theme.notice(SYNTHETIC_NOTICE)
    st.write("")

    (cnn, e1), (lstm, e2), (lr, e3) = load_cnn(), load_lstm(), load_lr()
    for name, agent, err in (("CNN", cnn, e1), ("LSTM", lstm, e2), ("Logistic Regression", lr, e3)):
        if agent is None:
            st.error(f"The {name} agent is unavailable: {err}")
    if None in (cnn, lstm, lr):
        return

    results, basket = st.session_state["cnn_results"], st.session_state["basket"]
    c1, c2 = st.columns(2)
    c1.metric("Product images analysed (Agent 1)", len(results))
    c2.metric("Basket aisle IDs analysed (Agent 2)", len(basket["ids"]) if basket else 0)
    if not results:
        st.info("Upload product images on the **Product Recognition** page first.")
    if not basket:
        st.info("Analyse a basket on the **Basket Analysis** page first.")

    if st.button("Run checkout analysis", type="primary", disabled=not (results and basket)):
        try:
            st.session_state["checkout"] = run_checkout(results, basket["ids"], lstm, lr, cnn.threshold)
        except AgentError as exc:
            invalidate_checkout()
            st.error(str(exc))

    result = st.session_state["checkout"]
    if not result:
        return

    st.divider()
    d = result["decision"]
    left, right = st.columns([3, 2])
    with left:
        theme.decision_banner(d["decision"], d["flag_probability"])
    with right:
        st.plotly_chart(charts.gauge(d["flag_probability"]), width="stretch")

    for w in result["warnings"]:
        (st.warning if w["level"] == "warning" else st.info)(w["message"])

    t1, t2, t3 = st.tabs(["Agent summary", "Why this decision", "Report"])
    with t1:
        a, b, c = st.columns(3)
        with a:
            st.markdown("##### Agent 1 · CNN")
            for p in result["products"]:
                st.markdown(f"- {p['label']} - {p['confidence']:.1%}" + (" ⚠️ low" if p["low_confidence"] else ""))
        with b:
            st.markdown("##### Agent 2 · LSTM")
            st.metric("Anomaly score", f"{result['anomaly']['score']:.3f}")
            st.caption("Top next aisle: " + (result["next_aisles"][0]["aisle"] if result["next_aisles"] else "n/a"))
        with c:
            st.markdown("##### Agent 3 · Logistic regression")
            st.metric("Prediction", d["decision"])
            st.caption("Trained on synthetic labels.")
    with t2:
        st.plotly_chart(charts.contribution_chart(d), width="stretch")
        table = pd.DataFrame([{"Feature": FEATURE_LABELS[c["feature"]], "Value": c["value"],
                               "Standardised": c["standardised"], "Coefficient": c["coefficient"],
                               "Contribution": c["contribution"]} for c in d["contributions"]])
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Contribution = coefficient x standardised value. Contributions plus the intercept "
                   f"({d['intercept']:+.3f}) give the log-odds of the 'flag' class.")
    with t3:
        markdown = build_markdown_report(result)
        st.markdown(markdown)
        d1, d2 = st.columns(2)
        d1.download_button("Download report (.md)", markdown, "checkout_report.md", "text/markdown", width="stretch")
        d2.download_button("Download data (.json)", build_json_report(result), "checkout_report.json",
                           "application/json", width="stretch")
