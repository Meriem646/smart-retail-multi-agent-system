import json

import numpy as np
import pytest
from PIL import Image

from agents import InputValidationError
from core import analyze_checkout, build_json_report, build_markdown_report, run_checkout
from core.mapping import CsvMapping, NoMapping, load_mapper


def _fake(conf):
    return {"name": "x.png", "predicted_class": "190_tissue", "label": "Tissue (RPC #190)",
            "confidence": conf, "low_confidence": conf < 0.6}


def test_reproduces_integration_notebook_result(lstm, lr):
    """Notebook: 1 image @ 53.48% confidence + basket [1..5] -> FLAG, 98.92%."""
    out = run_checkout([_fake(0.5348)], [1, 2, 3, 4, 5], lstm, lr, 0.6)
    assert out["decision"]["decision"] == "FLAG FOR REVIEW"
    assert out["decision"]["flag_probability"] == pytest.approx(0.9892, abs=1e-4)
    assert out["features"]["cnn_low_confidence_count"] == 1
    assert out["features"]["basket_size"] == 5


def test_feature_order_and_values(lstm, lr):
    out = run_checkout([_fake(0.9), _fake(0.7), _fake(0.5)], [24, 83, 123], lstm, lr, 0.6)
    f = out["features"]
    assert f["cnn_mean_confidence"] == pytest.approx(0.7) and f["cnn_min_confidence"] == 0.5
    assert f["cnn_low_confidence_count"] == 1 and f["basket_size"] == 3


def test_warnings(lstm, lr):
    out = run_checkout([_fake(0.9)], [1, 2, 3, 4, 5], lstm, lr, 0.6)
    text = " ".join(w["message"] for w in out["warnings"])
    assert "above the 0-5 range" in text and "no product-to-aisle" in text


def test_end_to_end_with_real_cnn(cnn, lstm, lr):
    rng = np.random.default_rng(3)
    imgs = [(f"{i}.png", Image.fromarray(rng.integers(0, 255, (90, 90, 3), dtype=np.uint8))) for i in range(3)]
    out = analyze_checkout(imgs, [24, 83, 123], cnn, lstm, lr)
    assert out["decision"]["decision"] in ("APPROVE", "FLAG FOR REVIEW")
    assert len(out["products"]) == 3
    json.loads(build_json_report(out))
    md = build_markdown_report(out)
    assert "SYNTHETIC" in md and "Final decision" in md


def test_pipeline_validation(lstm, lr):
    with pytest.raises(InputValidationError):
        run_checkout([], [1, 2], lstm, lr, 0.6)
    with pytest.raises(InputValidationError):
        run_checkout([_fake(0.9)], [], lstm, lr, 0.6)
    with pytest.raises(InputValidationError):
        run_checkout([_fake(0.9)], [999], lstm, lr, 0.6)


def test_mapping_hook(tmp_path, lstm):
    assert not load_mapper(tmp_path / "absent.csv", set(lstm.aisle_names)).available
    with pytest.raises(InputValidationError):
        NoMapping().aisle_ids_for([_fake(0.9)])
    f = tmp_path / "m.csv"
    f.write_text("class_name,aisle_id\n# comment\n190_tissue,24\n")
    m = CsvMapping(f, set(lstm.aisle_names))
    assert m.aisle_ids_for([_fake(0.9), _fake(0.8)]) == [24, 24]
    with pytest.raises(InputValidationError):
        m.aisle_ids_for([{**_fake(0.9), "predicted_class": "148_candy"}])
    f.write_text("class_name,aisle_id\n190_tissue,9999\n")
    with pytest.raises(InputValidationError):
        CsvMapping(f, set(lstm.aisle_names))
