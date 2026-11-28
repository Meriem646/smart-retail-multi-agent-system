"""Central configuration for the Smart Retail multi-agent checkout app.

Everything that is tied to the *trained* models (feature order, thresholds,
token rules) is NOT hard-coded here: it is read from the saved model files at
load time.  This module only holds file locations and a few documented
constants taken from the training notebooks.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Model files can live elsewhere: set SMART_RETAIL_MODELS_DIR to override.
MODELS_DIR = Path(os.environ.get("SMART_RETAIL_MODELS_DIR", ROOT / "models"))

CNN_PATH = MODELS_DIR / "cnn_agent.pth"
LSTM_PATH = MODELS_DIR / "lstm_aisle_model.keras"
LSTM_PREPROCESSING_PATH = MODELS_DIR / "lstm_preprocessing.pkl"
LR_PATH = MODELS_DIR / "logistic_regression_balanced.pkl"
# Optional, user-supplied (see core/mapping.py). Absent by default: no mapping is invented.
MAPPING_CSV = MODELS_DIR / "product_aisle_mapping.csv"

# Input guard rails (UI-level, not model properties).
MAX_IMAGES = 30
MAX_IMAGE_MB = 10
MAX_BASKET_INPUT = 200
ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]

# Ranges of the SIMULATED data the logistic regression was trained on
# (logistic-regression notebook: basket_size ~ randint(1, 13),
# lstm_anomaly_score ~ uniform(0, 5)).  Used only to warn when a real
# checkout falls outside what the model ever saw.
LR_TRAINING_RANGES = {
    "lstm_anomaly_score": (0.0, 5.0),
    "basket_size": (1, 12),
}

APP_TITLE = "Smart Retail Checkout"
