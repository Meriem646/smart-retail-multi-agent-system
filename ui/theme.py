"""Visual theme: palette, CSS and small HTML helpers."""
from __future__ import annotations

import html

import streamlit as st

PRIMARY = "#4F46E5"
APPROVE = "#16A34A"
FLAG = "#DC2626"
WARN = "#D97706"
MUTED = "#64748B"
INK = "#0F172A"
CNN_COLOR, LSTM_COLOR, LR_COLOR = "#0EA5E9", "#8B5CF6", "#F59E0B"

_CSS = f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
.sr-header h1 {{ font-size: 2rem; margin-bottom: .1rem; color: {INK}; }}
.sr-header p {{ color: {MUTED}; margin-top: 0; font-size: 1.02rem; }}
.sr-card {{ border: 1px solid #E2E8F0; border-radius: 14px; padding: 1rem 1.1rem;
            background: #fff; box-shadow: 0 1px 2px rgba(15,23,42,.05); min-height: 280px; }}
.sr-card h4 {{ margin: 0 0 .15rem 0; font-size: 1.05rem; color: {INK}; }}
.sr-card .sub {{ color: {MUTED}; font-size: .85rem; margin-bottom: .6rem; }}
.sr-card ul {{ margin: .4rem 0 0 0; padding-left: 1.1rem; color: #334155; font-size: .88rem; }}
.sr-pill {{ display: inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .78rem;
            font-weight: 600; margin-bottom: .4rem; }}
.sr-ok {{ background: #DCFCE7; color: #166534; }}
.sr-bad {{ background: #FEE2E2; color: #991B1B; }}
.sr-low {{ background: #FEF3C7; color: #92400E; }}
.sr-decision {{ border-radius: 16px; padding: 1.4rem 1.6rem; color: #fff; }}
.sr-decision.approve {{ background: linear-gradient(135deg, #15803D, {APPROVE}); }}
.sr-decision.flag {{ background: linear-gradient(135deg, #B91C1C, {FLAG}); }}
.sr-decision .kicker {{ text-transform: uppercase; letter-spacing: .08em; font-size: .75rem; opacity: .85; }}
.sr-decision .verdict {{ font-size: 2.2rem; font-weight: 800; line-height: 1.15; }}
.sr-decision .prob {{ opacity: .95; margin-top: .2rem; }}
.sr-notice {{ border-left: 4px solid {WARN}; background: #FFFBEB; padding: .7rem 1rem;
              border-radius: 6px; color: #78350F; font-size: .9rem; }}
.sr-flow {{ display: flex; gap: .6rem; align-items: stretch; flex-wrap: wrap; }}
.sr-step {{ flex: 1; min-width: 180px; border-radius: 12px; padding: .8rem 1rem; color: #fff; font-size: .88rem; }}
.sr-step b {{ display: block; font-size: .95rem; margin-bottom: .15rem; }}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="sr-header"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def notice(text: str) -> None:
    st.markdown(f'<div class="sr-notice">{html.escape(text)}</div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "ok") -> str:
    return f'<span class="sr-pill sr-{kind}">{html.escape(text)}</span>'


def decision_banner(decision: str, flag_probability: float) -> None:
    kind = "flag" if decision == "FLAG FOR REVIEW" else "approve"
    st.markdown(
        f'<div class="sr-decision {kind}"><div class="kicker">Checkout decision</div>'
        f'<div class="verdict">{"⚠️" if kind == "flag" else "✅"} {html.escape(decision)}</div>'
        f'<div class="prob">Flag probability (synthetic-label model): {flag_probability:.1%}</div></div>',
        unsafe_allow_html=True,
    )
