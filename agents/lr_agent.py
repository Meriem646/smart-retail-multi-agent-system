"""Agent 3 - Logistic Regression checkout decision (scikit-learn Pipeline).

IMPORTANT: this model was trained on SIMULATED features with SYNTHETIC labels
generated from a hand-written risk formula.  Its output is a demonstration
score, not a validated fraud probability.
"""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .errors import InputValidationError, ModelLoadError

FEATURE_ORDER = [
    "cnn_mean_confidence",
    "cnn_min_confidence",
    "cnn_low_confidence_count",
    "lstm_anomaly_score",
    "basket_size",
]

FEATURE_LABELS = {
    "cnn_mean_confidence": "CNN mean confidence",
    "cnn_min_confidence": "CNN min confidence",
    "cnn_low_confidence_count": "CNN low-confidence count",
    "lstm_anomaly_score": "LSTM anomaly score",
    "basket_size": "Basket size",
}


class LRAgent:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.scaler = pipeline.named_steps["scaler"]
        self.classifier = pipeline.named_steps["classifier"]

    @classmethod
    def load(cls, path: Path) -> "LRAgent":
        path = Path(path)
        if not path.is_file():
            raise ModelLoadError(f"Logistic Regression file not found: {path}")
        try:
            pipeline = joblib.load(path)
        except Exception as exc:
            raise ModelLoadError(f"Could not load the Logistic Regression model: {exc}") from exc
        steps = getattr(pipeline, "named_steps", {})
        if "scaler" not in steps or "classifier" not in steps:
            raise ModelLoadError("Expected a Pipeline with 'scaler' and 'classifier' steps.")
        trained_order = list(pipeline.named_steps["scaler"].feature_names_in_)
        if trained_order != FEATURE_ORDER:
            raise ModelLoadError(f"Feature order in the model {trained_order} differs from {FEATURE_ORDER}.")
        return cls(pipeline)

    def info(self) -> dict:
        return {
            "steps": "StandardScaler + LogisticRegression",
            "class_weight": str(self.classifier.class_weight),
            "features": FEATURE_ORDER,
        }

    @staticmethod
    def validate_features(features: dict) -> dict:
        missing = [f for f in FEATURE_ORDER if f not in features]
        if missing:
            raise InputValidationError(f"Missing features: {missing}")
        clean = {}
        for name in FEATURE_ORDER:
            value = features[name]
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise InputValidationError(f"Feature '{name}' must be a number.")
            value = float(value)
            if not math.isfinite(value):
                raise InputValidationError(f"Feature '{name}' must be finite.")
            clean[name] = value
        for name in ("cnn_mean_confidence", "cnn_min_confidence"):
            if not 0.0 <= clean[name] <= 1.0:
                raise InputValidationError(f"'{name}' must be between 0 and 1.")
        if clean["cnn_low_confidence_count"] < 0 or clean["lstm_anomaly_score"] < 0:
            raise InputValidationError("Counts and anomaly scores cannot be negative.")
        if clean["basket_size"] < 1:
            raise InputValidationError("basket_size must be at least 1.")
        return clean

    def predict(self, features: dict) -> dict:
        clean = self.validate_features(features)
        frame = pd.DataFrame([clean], columns=FEATURE_ORDER)       # exact trained order

        prediction = int(self.pipeline.predict(frame)[0])
        flag_probability = float(self.pipeline.predict_proba(frame)[0][1])

        # Per-feature contribution to the log-odds (coefficient x standardised value);
        # these sum with the intercept to the model's logit.
        scaled = self.scaler.transform(frame)[0]
        coefs = self.classifier.coef_[0]
        contributions = [{
            "feature": name,
            "label": FEATURE_LABELS[name],
            "value": clean[name],
            "standardised": float(z),
            "coefficient": float(c),
            "contribution": float(z * c),
        } for name, z, c in zip(FEATURE_ORDER, scaled, coefs)]

        return {
            "prediction": prediction,
            "decision": "FLAG FOR REVIEW" if prediction == 1 else "APPROVE",
            "flag_probability": flag_probability,
            "intercept": float(self.classifier.intercept_[0]),
            "contributions": contributions,
        }
