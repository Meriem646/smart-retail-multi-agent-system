"""Glue between the three agents (mirrors ``analyze_checkout`` in the
integration notebook, split so the UI can reuse stored CNN results)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

import numpy as np
from PIL import Image

from agents import CNNAgent, InputValidationError, LRAgent, LSTMAgent
from config import LR_TRAINING_RANGES

SYNTHETIC_NOTICE = (
    "The checkout decision comes from a logistic regression trained on SIMULATED "
    "features with SYNTHETIC labels. It is a prototype demonstration score, "
    "not a scientifically validated fraud probability."
)


def aggregate_cnn(cnn_results: Sequence[dict], threshold: float) -> dict:
    """The three CNN features used by the logistic regression."""
    if not cnn_results:
        raise InputValidationError("At least one product image is required.")
    confidences = [r["confidence"] for r in cnn_results]
    return {
        "cnn_mean_confidence": float(np.mean(confidences)),
        "cnn_min_confidence": float(np.min(confidences)),
        "cnn_low_confidence_count": int(sum(c < threshold for c in confidences)),
    }


def _warnings(cnn_features, anomaly, basket_ids, n_images, max_len) -> list[dict]:
    out = []
    lo, hi = LR_TRAINING_RANGES["lstm_anomaly_score"]
    if anomaly["score"] > hi:
        out.append({"level": "warning", "message": (
            f"LSTM anomaly score {anomaly['score']:.2f} is above the 0-{hi:g} range the "
            "logistic regression saw in (simulated) training, so the model is extrapolating.")})
    blo, bhi = LR_TRAINING_RANGES["basket_size"]
    if not blo <= len(basket_ids) <= bhi:
        out.append({"level": "warning", "message": (
            f"Basket size {len(basket_ids)} is outside the {blo}-{bhi} range used in simulated training.")})
    if anomaly["truncated"]:
        out.append({"level": "info", "message": (
            f"The LSTM only scores the first {max_len} aisles (training prefix truncation); "
            f"basket_size still counts all {len(basket_ids)} entries, as in the notebook.")})
    if n_images != len(basket_ids):
        out.append({"level": "warning", "message": (
            f"{n_images} product image(s) but {len(basket_ids)} aisle ID(s). There is no product-to-aisle "
            "mapping yet, so the two inputs are not linked item by item.")})
    if cnn_features["cnn_low_confidence_count"]:
        out.append({"level": "info", "message": (
            f"{cnn_features['cnn_low_confidence_count']} product(s) were recognised below the "
            "CNN's low-confidence threshold.")})
    return out


def run_checkout(cnn_results: Sequence[dict], basket_aisle_ids: Sequence[int],
                 lstm: LSTMAgent, lr: LRAgent, cnn_threshold: float) -> dict:
    """Combine stored CNN results + a basket into the final checkout decision."""
    basket = lstm.validate_basket(basket_aisle_ids)
    cnn_features = aggregate_cnn(cnn_results, cnn_threshold)
    anomaly = lstm.anomaly(basket)

    features = {
        **cnn_features,
        "lstm_anomaly_score": anomaly["score"],
        "basket_size": len(basket),
    }
    decision = lr.predict(features)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "products": [{k: v for k, v in r.items() if k != "probabilities"} for r in cnn_results],
        "cnn_threshold": cnn_threshold,
        "basket_aisle_ids": basket,
        "next_aisles": lstm.predict_next_aisles(basket),
        "anomaly": anomaly,
        "features": features,
        "decision": decision,
        "warnings": _warnings(cnn_features, anomaly, basket, len(cnn_results), lstm.max_length),
        "notice": SYNTHETIC_NOTICE,
    }


def analyze_checkout(images: Sequence[tuple[str, Image.Image]], basket_aisle_ids: Sequence[int],
                     cnn: CNNAgent, lstm: LSTMAgent, lr: LRAgent) -> dict:
    """End-to-end helper: images + aisle IDs -> checkout result."""
    cnn_results = cnn.predict(images)
    return run_checkout(cnn_results, basket_aisle_ids, lstm, lr, cnn.threshold)
