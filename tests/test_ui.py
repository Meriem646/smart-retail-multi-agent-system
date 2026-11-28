"""Headless UI smoke tests with Streamlit's AppTest (no browser needed)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")

TIMEOUT = 120
PAGES = ["dashboard", "recognition", "basket", "checkout", "about"]


def _page(name):
    return AppTest.from_string(
        "import agents\nimport streamlit as st\nfrom ui.state import init_state\n"
        f"init_state()\nfrom ui.pages import {name}\n{name}.render()\n", default_timeout=TIMEOUT)


@pytest.mark.parametrize("name", PAGES)
def test_page_renders_without_exception(name):
    at = _page(name).run()
    assert not at.exception, at.exception


def test_full_app_entrypoint():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception


def test_basket_analysis_flow():
    at = _page("basket").run()
    at.text_area[0].set_value("24, 83, 123, 120, 84").run()
    at.button[2].click().run()          # presets are 0 and 1; "Analyse basket" is next
    assert not at.exception, at.exception
    basket = at.session_state["basket"]
    assert basket["ids"] == [24, 83, 123, 120, 84] and basket["anomaly"]["score"] > 0


def test_basket_invalid_input_shows_error():
    at = _page("basket").run()
    at.text_area[0].set_value("1, abc").run()
    assert at.error and "abc" in at.error[0].value


def test_checkout_flow_with_seeded_state():
    at = _page("checkout")
    at.session_state["cnn_results"] = [{"name": "a.png", "predicted_class": "131_chocolate",
                                        "label": "Chocolate (RPC #131)", "confidence": 0.93,
                                        "low_confidence": False, "probabilities": {}}]
    at.session_state["basket"] = {"ids": [24, 83, 123, 120, 84], "next_aisles": [], "anomaly": {}}
    at.run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    result = at.session_state["checkout"]
    assert result["decision"]["decision"] in ("APPROVE", "FLAG FOR REVIEW")
    assert any("FLAG" in m.value or "APPROVE" in m.value for m in at.markdown)


def test_checkout_button_disabled_without_inputs():
    at = _page("checkout").run()
    assert at.button[0].disabled


def _png_bytes(seed=0):
    import io

    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (80, 60, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_recognition_upload_flow_with_good_and_bad_files():
    at = _page("recognition").run()
    uploader = at.file_uploader[0]
    (uploader.upload("a.png", _png_bytes(1), "image/png")
     .upload("b.png", _png_bytes(2), "image/png")
     .upload("broken.png", b"this is not an image", "image/png"))
    at.run()
    assert not at.exception, at.exception
    results = at.session_state["cnn_results"]
    assert len(results) == 2                                   # the broken file is skipped, not fatal
    assert any("broken.png" in w.value for w in at.warning)
    assert all(0.0 <= r["confidence"] <= 1.0 for r in results)
    assert at.session_state["checkout"] is None                # new images invalidate old decision
