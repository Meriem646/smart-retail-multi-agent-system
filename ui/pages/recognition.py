from __future__ import annotations

import streamlit as st

import config
from agents import InputValidationError
from agents.cnn_agent import load_pil_image
from ui import charts, theme
from ui.services import load_cnn
from ui.state import clear_images, invalidate_checkout


def _process(files, cnn) -> None:
    valid, errors = [], []
    for f in files:
        data = f.getvalue()
        try:
            valid.append((f.name, data, load_pil_image(data, f.name)))
        except InputValidationError as exc:
            errors.append(str(exc))
    with st.spinner("Running the CNN..."):
        results = cnn.predict([(n, im) for n, _, im in valid]) if valid else []
    st.session_state.update(
        images=[{"name": n, "bytes": b} for n, b, _ in valid], cnn_results=results, cnn_errors=errors,
        cnn_signature=tuple((f.name, f.size) for f in files))
    invalidate_checkout()


def render() -> None:
    theme.page_header("Product Recognition", "Agent 1 - CNN classifies each cropped product image.")
    cnn, error = load_cnn()
    if cnn is None:
        st.error(f"The CNN agent could not be loaded: {error}")
        return

    st.caption("The CNN was trained on already-cropped product images (one product per image), "
               "not complete checkout scenes. Classes: " + ", ".join(cnn.class_names))
    files = st.file_uploader(
        "Upload cropped product images", type=config.ALLOWED_IMAGE_TYPES, accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_key']}",
        help=f"Up to {config.MAX_IMAGES} images, {config.MAX_IMAGE_MB} MB each.")

    if files:
        if len(files) > config.MAX_IMAGES:
            st.error(f"Too many images: only the first {config.MAX_IMAGES} are analysed.")
            files = files[: config.MAX_IMAGES]
        if tuple((f.name, f.size) for f in files) != st.session_state["cnn_signature"]:
            _process(files, cnn)

    for message in st.session_state["cnn_errors"]:
        st.warning(f"Skipped: {message}")

    results, images = st.session_state["cnn_results"], st.session_state["images"]
    if not results:
        st.info("Upload one or more product images to see predictions.")
        return

    confs = [r["confidence"] for r in results]
    low = sum(r["low_confidence"] for r in results)
    a, b, c, d = st.columns(4)
    a.metric("Products", len(results))
    b.metric("Mean confidence", f"{sum(confs) / len(confs):.1%}")
    c.metric("Min confidence", f"{min(confs):.1%}")
    d.metric("Low-confidence", low)
    st.plotly_chart(charts.confidence_chart(results, cnn.threshold), width="stretch")

    cols = st.columns(3)
    for i, (res, img) in enumerate(zip(results, images)):
        with cols[i % 3], st.container(border=True):
            st.image(img["bytes"], width=180)
            st.markdown(f"**{res['label']}**")
            st.markdown(theme.pill("Low confidence", "low") if res["low_confidence"]
                        else theme.pill("Confident", "ok"), unsafe_allow_html=True)
            st.progress(res["confidence"], text=f"Confidence {res['confidence']:.1%}")
            with st.expander("All class probabilities"):
                for cls, p in sorted(res["probabilities"].items(), key=lambda kv: -kv[1]):
                    st.progress(p, text=f"{cls}: {p:.1%}")
            st.caption(res["name"])

    st.button("Clear images", on_click=clear_images)
