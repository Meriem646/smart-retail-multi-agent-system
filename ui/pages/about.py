from __future__ import annotations

import streamlit as st

from ui import theme


def render() -> None:
    theme.page_header("About & Limitations", "What this prototype does, and what it does not claim.")
    st.markdown("""
### What is integrated
| Agent | Framework | Role |
|---|---|---|
| CNN (`RetailCNN`) | PyTorch | Classifies a cropped product image into 5 RPC categories and reports a confidence |
| LSTM | TensorFlow / Keras | Predicts the next aisle and scores a basket by mean negative log-likelihood |
| Logistic Regression | scikit-learn | Turns 5 summary features into APPROVE / FLAG FOR REVIEW |

All architectures, weights, class lists, normalisation statistics and token rules are loaded from the
saved files. Nothing is re-trained or re-implemented with different parameters.

### Known limitations
- **No product-to-aisle mapping.** The CNN's categories come from the RPC dataset; the LSTM's 134 aisles come from
  Instacart. Aisle IDs are therefore entered separately and the two inputs are *not* linked item by item.
  A validated mapping can be added later (see `core/mapping.py`).
- **The logistic regression is trained on synthetic data.** Its features were simulated and its labels were
  generated from a hand-written risk formula. Its output is a demonstration score, **not** a scientifically
  validated fraud probability, and should not be used for real decisions.
- **Out-of-range inputs.** The simulated training used anomaly scores in 0-5 and baskets of 1-12 items. Real LSTM
  scores can exceed 5 (random baskets average well above it), in which case the model extrapolates. The app warns
  when this happens.
- **Cropped images only.** The CNN does not detect products in a full checkout scene.
- **Closed-set classifier.** The CNN always picks one of its 5 classes; it has no 'unknown' class, so a non-product
  image can still receive a high confidence. Confidence is a softmax score, not a calibrated probability.
- **`basket_size` counts all entered aisle IDs**, even beyond the LSTM's 20-aisle window, exactly as in the
  integration notebook.
""")
