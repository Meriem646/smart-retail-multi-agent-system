# Smart Retail Multi-Agent Checkout

Streamlit prototype that runs three trained agents on one checkout:

| Agent | Framework | Role |
|---|---|---|
| 1. CNN (`RetailCNN`) | PyTorch | Classifies a **cropped** product image (128x128) into 5 RPC categories + confidence (low-confidence threshold 0.60, read from the checkpoint) |
| 2. LSTM | TensorFlow/Keras | Next-aisle prediction and anomaly score (mean negative log-likelihood), sequence length 20, 136 tokens / 134 aisles |
| 3. Logistic Regression | scikit-learn | 5 features -> `APPROVE` / `FLAG FOR REVIEW` + flag probability |

Features, in this exact order: `cnn_mean_confidence, cnn_min_confidence, cnn_low_confidence_count, lstm_anomaly_score, basket_size`.

## Installation
Python 3.10-3.12 recommended.
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
`scikit-learn` is pinned to 1.6.1 because that version created the saved pipeline.

## Run
```bash
streamlit run app.py
```
Model files are expected in `models/` (`cnn_agent.pth`, `lstm_aisle_model.keras`, `lstm_preprocessing.pkl`, `logistic_regression_balanced.pkl`). To keep them elsewhere: `SMART_RETAIL_MODELS_DIR=/path/to/models streamlit run app.py`.

## Using the app
1. **Product Recognition** - upload one or more cropped product images.
2. **Basket Analysis** - type aisle IDs (in scan order) or pick aisles by name; two example baskets are provided.
3. **Checkout Decision** - run the analysis, read the decision, the per-feature contributions, and download the report (.md / .json).

## Project structure
```
app.py            entry point + sidebar navigation
config.py         paths, limits, documented constants
agents/           cnn_agent.py, lstm_agent.py, lr_agent.py (loading + inference + validation)
core/             pipeline.py (glue), report.py, mapping.py (future product->aisle hook)
ui/               theme, charts, state, cached model loading, pages/
tests/            pytest suite (agents, pipeline, headless UI)
models/           trained files (+ mapping CSV example)
```
Tests: `pip install -r requirements-dev.txt && pytest tests`.

## Faithfulness to the trained models
Architectures, weights, class names, normalisation, thresholds, token rules (`token = aisle_id + 1`, PAD=0, BOS=1, prefix truncation, `X[t]=BOS/previous`, `Y[t]=actual`) are taken from the saved files and notebooks. The test suite reproduces the integration notebook's outputs (anomaly 5.6184 for `[1,2,3,4,5]`; flag probability 94.08% / 98.92% for the notebook samples).

## Limitations (please keep in your report)
- **No product-to-aisle mapping.** CNN categories (RPC dataset) and LSTM aisles (Instacart) share no ID space. Aisle IDs are entered separately; the two inputs are not linked item by item. A validated mapping can later be added as `models/product_aisle_mapping.csv` (`class_name,aisle_id`, see the `.example.csv` and `core/mapping.py`); no mapping is invented.
- **The logistic regression was trained on simulated features with synthetic labels** (hand-written risk formula). Its output is a demonstration score, **not** a scientifically validated fraud probability.
- **Out-of-range inputs.** Simulated training used anomaly scores 0-5 and baskets of 1-12 items. Real LSTM scores for arbitrary baskets are often above 5, so the model extrapolates; the app shows a warning.
- **Cropped images only.** No object detection on full checkout scenes.
- **Closed-set CNN.** It always picks one of 5 classes (no "unknown"); confidence is a softmax score and can be high for non-products.
- `basket_size` counts all entered aisle IDs, even beyond the LSTM's 20-aisle window (as in the integration notebook).
- `lstm_preprocessing.pkl` is loaded with `pickle`: only use files you trust.
- Import order matters: PyTorch is imported before TensorFlow (see `agents/__init__.py`) to avoid an LLVM duplicate-registration crash seen on some installs.
