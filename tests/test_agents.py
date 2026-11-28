"""Agent tests.  Reference numbers come from the saved outputs of the
Kaggle integration notebook."""
import numpy as np
import pytest

import config
from PIL import Image

from agents import InputValidationError, ModelLoadError, CNNAgent, LRAgent
from agents.cnn_agent import build_retail_cnn, load_pil_image
from agents.lstm_agent import parse_aisle_text


# ------------------------------------------------------------------ LSTM
def test_lstm_config_matches_spec(lstm):
    assert (lstm.max_length, lstm.vocab_size, len(lstm.aisle_names)) == (20, 136, 134)
    assert (lstm.pad_token, lstm.bos_token, lstm.offset) == (0, 1, 1)


def test_lstm_next_aisles_match_notebook(lstm):
    top = lstm.predict_next_aisles([1, 2, 3, 4, 5])
    assert [t["aisle"] for t in top] == ["fresh vegetables", "fresh fruits",
                                         "packaged vegetables fruits", "packaged cheese", "instant foods"]
    assert top[0]["probability"] == pytest.approx(0.0630, abs=5e-4)


def test_lstm_anomaly_matches_notebook(lstm):
    assert lstm.anomaly([1, 2, 3, 4, 5])["score"] == pytest.approx(5.6184, abs=1e-3)


def test_lstm_prefix_truncation(lstm):
    an = lstm.anomaly(list(range(1, 31)))
    assert an["truncated"] and an["scored_count"] == 20 and len(an["per_position"]) == 20


def test_lstm_single_item_basket(lstm):
    assert lstm.anomaly([24])["scored_count"] == 1


def test_lstm_coherent_basket_scores_lower_than_arbitrary(lstm):
    assert lstm.anomaly([24, 83, 123, 120, 84])["score"] < lstm.anomaly([1, 2, 3, 4, 5])["score"]


@pytest.mark.parametrize("bad", [[], [0], [135], [-1], [1.5], ["3"], [True], [None]])
def test_lstm_rejects_bad_baskets(lstm, bad):
    with pytest.raises(InputValidationError):
        lstm.anomaly(bad)


def test_parse_aisle_text():
    assert parse_aisle_text("1, 2 3\n4;5") == [1, 2, 3, 4, 5]
    for bad in ("", "  ", "1, x", "1.5", "-3"):
        with pytest.raises(InputValidationError):
            parse_aisle_text(bad)


# -------------------------------------------------------------------- LR
SAMPLE = {"cnn_mean_confidence": 0.85, "cnn_min_confidence": 0.53, "cnn_low_confidence_count": 1,
          "lstm_anomaly_score": 5.6184, "basket_size": 5}


def test_lr_matches_notebook(lr):
    out = lr.predict(SAMPLE)
    assert out["decision"] == "FLAG FOR REVIEW"
    assert out["flag_probability"] == pytest.approx(0.9408, abs=1e-4)


def test_lr_contributions_reproduce_probability(lr):
    out = lr.predict(SAMPLE)
    logit = sum(c["contribution"] for c in out["contributions"]) + out["intercept"]
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(out["flag_probability"], abs=1e-9)


def test_lr_can_approve(lr):
    out = lr.predict({**SAMPLE, "cnn_mean_confidence": 0.95, "cnn_min_confidence": 0.9,
                      "cnn_low_confidence_count": 0, "lstm_anomaly_score": 1.5, "basket_size": 4})
    assert out["decision"] == "APPROVE" and out["prediction"] == 0


@pytest.mark.parametrize("patch", [{"cnn_mean_confidence": 1.5}, {"basket_size": 0},
                                   {"lstm_anomaly_score": float("nan")}, {"lstm_anomaly_score": -1},
                                   {"cnn_low_confidence_count": "2"}])
def test_lr_rejects_bad_features(lr, patch):
    with pytest.raises(InputValidationError):
        lr.predict({**SAMPLE, **patch})


def test_lr_missing_feature(lr):
    with pytest.raises(InputValidationError):
        lr.predict({k: v for k, v in SAMPLE.items() if k != "basket_size"})


# ------------------------------------------------------------------- CNN
def _img(seed=0, size=(120, 90)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (*size, 3), dtype=np.uint8))


def test_cnn_config_from_checkpoint(cnn):
    assert cnn.class_names == ["196_stationery", "131_chocolate", "190_tissue", "173_personal_hygiene", "148_candy"]
    assert cnn.input_size == 128 and cnn.threshold == 0.6


def test_cnn_matches_notebook_code_path(cnn):
    """Re-run the notebook's literal preprocessing + forward pass and compare."""
    import torch
    from torchvision import transforms
    ck = torch.load(config.CNN_PATH, map_location="cpu", weights_only=False)
    model = build_retail_cnn(5)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(),
                             transforms.Normalize(mean=ck["normalization_mean"], std=ck["normalization_std"])])
    img = _img()
    with torch.no_grad():
        probs = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)
    conf, idx = torch.max(probs, dim=1)
    res = cnn.predict([("x.png", img)])[0]
    assert res["predicted_class"] == ck["class_names"][idx.item()]
    assert res["confidence"] == pytest.approx(conf.item(), abs=1e-6)
    assert res["low_confidence"] == (conf.item() < ck["low_confidence_threshold"])


def test_cnn_batch_equals_single(cnn):
    imgs = [(f"{i}.png", _img(i, (80 + i * 7, 60))) for i in range(4)]
    batch = cnn.predict(imgs)
    for (name, im), b in zip(imgs, batch):
        single = cnn.predict([(name, im)])[0]
        assert single["predicted_class"] == b["predicted_class"]
        assert single["confidence"] == pytest.approx(b["confidence"], abs=1e-5)
    assert sum(batch[0]["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)


def test_cnn_accepts_rgba_and_grayscale(cnn):
    rgba, gray = _img().convert("RGBA"), _img().convert("L")
    assert len(cnn.predict([("a", rgba), ("b", gray)])) == 2


def test_cnn_rejects_empty_input(cnn):
    with pytest.raises(InputValidationError):
        cnn.predict([])


def test_image_validation():
    for bad in (b"", b"not an image"):
        with pytest.raises(InputValidationError):
            load_pil_image(bad, "bad.png")


def test_missing_model_files_raise_clean_errors(tmp_path):
    with pytest.raises(ModelLoadError):
        CNNAgent.load(tmp_path / "nope.pth")
    with pytest.raises(ModelLoadError):
        LRAgent.load(tmp_path / "nope.pkl")
