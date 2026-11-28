"""Checkout report builders (Markdown + JSON) summarising all three agents."""
from __future__ import annotations

import json

from agents.lr_agent import FEATURE_LABELS


def build_markdown_report(result: dict) -> str:
    d, f, a = result["decision"], result["features"], result["anomaly"]
    lines = [
        "# Smart Retail Checkout Report",
        f"_Generated {result['timestamp']} (UTC)_",
        "",
        f"## Final decision: **{d['decision']}**",
        f"Flag probability (synthetic-label model): **{d['flag_probability']:.1%}**",
        "",
        f"> {result['notice']}",
        "",
        "## Agent 1 - CNN product recognition",
        f"Low-confidence threshold: {result['cnn_threshold']:.2f}",
        "",
        "| # | File | Predicted category | Confidence | Low confidence |",
        "|---|------|--------------------|-----------:|:--------------:|",
    ]
    for i, p in enumerate(result["products"], 1):
        lines.append(f"| {i} | {p['name']} | {p['label']} | {p['confidence']:.1%} | "
                     f"{'yes' if p['low_confidence'] else 'no'} |")
    lines += [
        "",
        "## Agent 2 - LSTM basket analysis",
        f"Aisle IDs entered: {', '.join(map(str, result['basket_aisle_ids']))}",
        f"Anomaly score (mean negative log-likelihood): **{a['score']:.4f}** "
        f"(uniform-guess reference: {a['uniform_reference']:.2f})",
        "",
        "Top predicted next aisles:",
    ]
    for n in result["next_aisles"]:
        lines.append(f"- {n['aisle']} (aisle {n['aisle_id']}): {n['probability']:.2%}")
    lines += [
        "",
        "## Agent 3 - Logistic regression checkout decision",
        "| Feature | Value | Contribution to log-odds |",
        "|---------|------:|-------------------------:|",
    ]
    for c in d["contributions"]:
        value = f"{c['value']:.4f}" if c["feature"] in ("cnn_mean_confidence", "cnn_min_confidence", "lstm_anomaly_score") \
            else f"{c['value']:.0f}"
        lines.append(f"| {FEATURE_LABELS[c['feature']]} | {value} | {c['contribution']:+.3f} |")
    lines.append(f"| Intercept | | {d['intercept']:+.3f} |")
    if result["warnings"]:
        lines += ["", "## Notes"]
        lines += [f"- {w['message']}" for w in result["warnings"]]
    return "\n".join(lines) + "\n"


def build_json_report(result: dict) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False)
