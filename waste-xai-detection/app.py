"""Streamlit demo: upload image -> YOLO detect/count/class -> optional Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.pipeline import WasteAnalysisPipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_DETECTOR = ROOT / "models" / "yolo_waste_best.pt"
DEFAULT_CLASSIFIER = ROOT / "models" / "efficientnet_b0_best.pt"


@st.cache_resource
def load_pipeline(
    detector_path: str,
    classifier_path: str,
    classifier_name: str,
    conf: float,
    use_cnn_refine: bool,
    enable_gradcam: bool,
):
    det = detector_path if Path(detector_path).exists() else "yolov8n.pt"
    clf = classifier_path if Path(classifier_path).exists() else None
    return WasteAnalysisPipeline(
        detector_weights=det,
        classifier_weights=clf,
        classifier_name=classifier_name,
        conf_threshold=conf,
        # YOLO labels by default; CNN only for Grad-CAM unless refine is enabled
        refine_with_classifier=use_cnn_refine and clf is not None,
        enable_gradcam=enable_gradcam and clf is not None,
    )


def main():
    st.set_page_config(page_title="Waste XAI Detection", layout="wide")
    st.title("Multi-Object Waste Detection & Explainable Classification")
    st.caption(
        "Upload a photo → YOLO detects, counts, and labels waste → optional Grad-CAM explanation"
    )

    with st.sidebar:
        st.header("Settings")
        detector_path = st.text_input("Detector weights (YOLO)", str(DEFAULT_DETECTOR))
        classifier_path = st.text_input(
            "CNN weights (optional, for Grad-CAM)", str(DEFAULT_CLASSIFIER)
        )
        classifier_name = st.selectbox(
            "CNN architecture",
            ["efficientnet_b0", "mobilenet_v2", "resnet50"],
            index=0,
        )
        conf = st.slider("YOLO confidence threshold", 0.1, 0.9, 0.35, 0.05)
        enable_gradcam = st.checkbox("Show Grad-CAM (needs CNN weights)", value=True)
        use_cnn_refine = st.checkbox(
            "Replace YOLO labels with CNN labels (not recommended)",
            value=False,
            help="Keep OFF. YOLO is stronger; CNN is mainly for explanations.",
        )
        st.info(
            "Primary model: YOLO (detect + count + class). "
            "CNN is optional for Grad-CAM only."
        )

    uploaded = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.write("Waiting for an image…")
        return

    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Could not read the uploaded image.")
        return

    pipe = load_pipeline(
        detector_path,
        classifier_path,
        classifier_name,
        conf,
        use_cnn_refine,
        enable_gradcam,
    )
    with st.spinner("Analyzing…"):
        result = pipe.analyze(image_bgr)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.subheader("Detected & Counted (YOLO)")
        st.image(cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.metric("Waste count", result.waste_count)
    st.write("Class summary:", result.class_summary)

    st.subheader("Per-object results")
    for obj in result.objects:
        st.write(
            f"**#{obj.index} — {obj.class_name}** | "
            f"confidence={obj.class_confidence:.2f} | "
            f"YOLO label={obj.detector_label} | "
            f"box={tuple(round(v, 1) for v in obj.box)}"
        )
        if obj.gradcam_bgr is not None:
            st.image(
                cv2.cvtColor(obj.gradcam_bgr, cv2.COLOR_BGR2RGB),
                caption=f"Grad-CAM for object #{obj.index}",
                width=280,
            )


if __name__ == "__main__":
    main()
