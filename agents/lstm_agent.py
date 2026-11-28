"""Agent 2 - LSTM basket analysis (TensorFlow / Keras).

Token rules (from ``lstm_preprocessing.pkl`` and the training notebook):
    token_id = aisle_id + aisle_offset ; PAD = 0 ; BOS = 1
    training truncation = prefix (first ``max_length`` aisles are kept)
    alignment: X[t] = BOS / previous aisle ; Y[t] = actual aisle
"""
from __future__ import annotations

import os
import pickle
import re
from pathlib import Path
from typing import Iterable

import numpy as np

from config import MAX_BASKET_INPUT
from .errors import InputValidationError, ModelLoadError

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def parse_aisle_text(text: str) -> list[int]:
    """Parse '1, 2 3\\n4' into [1, 2, 3, 4]; raises InputValidationError."""
    tokens = [t for t in re.split(r"[\s,;]+", (text or "").strip()) if t]
    if not tokens:
        raise InputValidationError("Enter at least one aisle ID.")
    out = []
    for tok in tokens:
        if not re.fullmatch(r"\d+", tok):
            raise InputValidationError(f"'{tok}' is not a valid aisle ID (use whole numbers).")
        out.append(int(tok))
    return out


class LSTMAgent:
    def __init__(self, model, preprocessing: dict):
        self.model = model
        self.aisle_names: dict[int, str] = {int(k): v for k, v in preprocessing["aisle_names"].items()}
        self.offset = int(preprocessing["aisle_offset"])
        self.max_length = int(preprocessing["max_length"])
        self.pad_token = int(preprocessing["pad_token"])
        self.bos_token = int(preprocessing["bos_token"])
        self.vocab_size = int(preprocessing["vocab_size"])
        self.token_rule = preprocessing.get("token_rule", "")
        self.alignment = preprocessing.get("training_alignment", "")
        self.truncation = preprocessing.get("training_truncation", "prefix")

    @classmethod
    def load(cls, model_path: Path, preprocessing_path: Path) -> "LSTMAgent":
        model_path, preprocessing_path = Path(model_path), Path(preprocessing_path)
        for p in (model_path, preprocessing_path):
            if not p.is_file():
                raise ModelLoadError(f"LSTM file not found: {p}")
        try:
            import tensorflow as tf
        except ImportError as exc:  # pragma: no cover
            raise ModelLoadError("TensorFlow is not installed. Run: pip install tensorflow") from exc
        try:
            with open(preprocessing_path, "rb") as f:
                preprocessing = pickle.load(f)  # trusted local file shipped with the project
            model = tf.keras.models.load_model(model_path)
        except Exception as exc:
            raise ModelLoadError(f"Could not load the LSTM model: {exc}") from exc

        required = {"aisle_names", "aisle_offset", "max_length", "pad_token", "bos_token", "vocab_size"}
        missing = required - set(preprocessing)
        if missing:
            raise ModelLoadError(f"lstm_preprocessing.pkl is missing keys: {sorted(missing)}")
        if model.input_shape[1] != preprocessing["max_length"]:
            raise ModelLoadError("Model input length does not match preprocessing max_length.")
        if model.output_shape[-1] != preprocessing["vocab_size"]:
            raise ModelLoadError("Model output size does not match preprocessing vocab_size.")
        return cls(model, preprocessing)

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        return {
            "input_length": self.max_length,
            "vocab_size": self.vocab_size,
            "aisles": len(self.aisle_names),
            "token_rule": self.token_rule,
        }

    # ------------------------------------------------------------ validation
    def validate_basket(self, basket: Iterable) -> list[int]:
        try:
            ids = list(basket)
        except TypeError as exc:
            raise InputValidationError("Basket must be a list of aisle IDs.") from exc
        if not ids:
            raise InputValidationError("The basket aisle sequence cannot be empty.")
        if len(ids) > MAX_BASKET_INPUT:
            raise InputValidationError(f"Basket is too long (max {MAX_BASKET_INPUT} aisle IDs).")
        clean = []
        for value in ids:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise InputValidationError(f"Aisle ID {value!r} is not a whole number.")
            if int(value) not in self.aisle_names:
                lo, hi = min(self.aisle_names), max(self.aisle_names)
                raise InputValidationError(f"Aisle ID {int(value)} is unknown (valid IDs: {lo}-{hi}).")
            clean.append(int(value))
        return clean

    # ------------------------------------------------------------- inference
    def predict_next_aisles(self, basket: Iterable, top_k: int = 5) -> list[dict]:
        """Top-k most likely next aisles after the basket so far."""
        basket = self.validate_basket(basket)
        tokens = [self.bos_token] + [a + self.offset for a in basket]
        tokens = tokens[: self.max_length]                       # prefix truncation
        padded = tokens + [self.pad_token] * (self.max_length - len(tokens))
        x = np.array([padded], dtype=np.int32)

        predictions = self.model.predict(x, verbose=0)
        probabilities = predictions[0, len(tokens) - 1]          # last real position

        results = []
        for token_id in np.argsort(probabilities)[-top_k:][::-1]:
            aisle_id = int(token_id) - self.offset
            if aisle_id in self.aisle_names:                      # drops PAD / BOS slots
                results.append({
                    "aisle_id": aisle_id,
                    "aisle": self.aisle_names[aisle_id],
                    "probability": float(probabilities[token_id]),
                })
        return results

    def anomaly(self, basket: Iterable) -> dict:
        """Average negative log-likelihood of the basket under the LSTM.

        Returns the score plus the per-position probabilities that produced it.
        """
        basket = self.validate_basket(basket)
        targets = [a + self.offset for a in basket][: self.max_length]   # prefix truncation
        inputs = [self.bos_token] + targets[:-1]                         # BOS + previous aisles
        inputs += [self.pad_token] * (self.max_length - len(inputs))
        x = np.array([inputs], dtype=np.int32)

        predictions = self.model.predict(x, verbose=0)[0]
        actual = np.array([predictions[pos, tok] for pos, tok in enumerate(targets)])
        actual = np.clip(actual, 1e-9, 1.0)
        score = float(-np.mean(np.log(actual)))

        per_position = [{
            "position": i + 1,
            "aisle_id": tok - self.offset,
            "aisle": self.aisle_names[tok - self.offset],
            "probability": float(p),
            "surprisal": float(-np.log(p)),
        } for i, (tok, p) in enumerate(zip(targets, actual))]

        return {
            "score": score,
            "scored_count": len(targets),
            "input_count": len(basket),
            "truncated": len(basket) > self.max_length,
            "per_position": per_position,
            "uniform_reference": float(np.log(len(self.aisle_names))),
        }
