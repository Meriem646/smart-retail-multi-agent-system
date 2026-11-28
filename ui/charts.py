"""Plotly figures (transparent background, shared palette)."""
from __future__ import annotations

import plotly.graph_objects as go

from . import theme


def _base(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=theme.INK), showlegend=False)
    return fig


def confidence_chart(results: list[dict], threshold: float) -> go.Figure:
    labels = [f"{i}. {r['label'].split(' (')[0]}" for i, r in enumerate(results, 1)]
    colors = [theme.WARN if r["low_confidence"] else theme.CNN_COLOR for r in results]
    fig = go.Figure(go.Bar(x=labels, y=[r["confidence"] for r in results], marker_color=colors,
                           text=[f"{r['confidence']:.0%}" for r in results], textposition="outside"))
    fig.add_hline(y=threshold, line_dash="dash", line_color=theme.FLAG,
                  annotation_text=f"low-confidence threshold {threshold:.2f}", annotation_position="top left")
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%")
    fig.update_layout(title="CNN confidence per product")
    return _base(fig)


def next_aisle_chart(items: list[dict]) -> go.Figure:
    items = list(reversed(items))
    fig = go.Figure(go.Bar(y=[i["aisle"] for i in items], x=[i["probability"] for i in items], orientation="h",
                           marker_color=theme.LSTM_COLOR, text=[f"{i['probability']:.1%}" for i in items],
                           textposition="outside"))
    fig.update_xaxes(tickformat=".0%", range=[0, max(i["probability"] for i in items) * 1.25])
    fig.update_layout(title="Top predicted next aisles")
    return _base(fig)


def surprisal_chart(anomaly: dict) -> go.Figure:
    pts = anomaly["per_position"]
    fig = go.Figure(go.Bar(x=[f"{p['position']}. {p['aisle']}" for p in pts], y=[p["surprisal"] for p in pts],
                           marker_color=theme.LSTM_COLOR,
                           customdata=[p["probability"] for p in pts],
                           hovertemplate="%{x}<br>surprise %{y:.2f}<br>LSTM probability %{customdata:.2%}<extra></extra>"))
    fig.add_hline(y=anomaly["score"], line_color=theme.FLAG, line_dash="dash",
                  annotation_text=f"anomaly score {anomaly['score']:.2f}", annotation_position="top left")
    fig.add_hline(y=anomaly["uniform_reference"], line_color=theme.MUTED, line_dash="dot",
                  annotation_text=f"uniform guess {anomaly['uniform_reference']:.2f}", annotation_position="bottom right")
    fig.update_layout(title="Surprise of each aisle (-log probability given the previous aisles)")
    fig.update_xaxes(tickangle=-35)
    return _base(fig, 340)


def gauge(flag_probability: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=flag_probability * 100, number=dict(suffix="%", valueformat=".1f"),
        title=dict(text="Flag probability"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=theme.INK, thickness=.25),
                   steps=[dict(range=[0, 50], color="#BBF7D0"), dict(range=[50, 100], color="#FECACA")],
                   threshold=dict(line=dict(color=theme.INK, width=3), thickness=.8, value=50))))
    return _base(fig, 250)


def contribution_chart(decision: dict) -> go.Figure:
    rows = decision["contributions"] + [{"label": "Intercept", "contribution": decision["intercept"]}]
    rows = list(reversed(rows))
    fig = go.Figure(go.Bar(y=[r["label"] for r in rows], x=[r["contribution"] for r in rows], orientation="h",
                           marker_color=[theme.FLAG if r["contribution"] > 0 else theme.APPROVE for r in rows],
                           text=[f"{r['contribution']:+.2f}" for r in rows], textposition="outside"))
    fig.update_layout(title="What pushed the decision (log-odds: red -> flag, green -> approve)")
    fig.update_xaxes(zeroline=True, zerolinecolor=theme.MUTED)
    return _base(fig, 320)
