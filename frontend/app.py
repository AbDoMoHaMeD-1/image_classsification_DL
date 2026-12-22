"""Streamlit interface for predictions and model evaluation results."""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

st.set_page_config(page_title="Scene Classifier", page_icon="🖼️", layout="wide")
st.title("🖼️ Image Classification System")
st.caption("Classify scene images with a CNN trained from scratch or VGG16 transfer learning.")

with st.sidebar:
    st.header("Prediction settings")
    model_name = st.selectbox(
        "Deep learning model",
        options=["cnn", "vgg16"],
        format_func=lambda name: "CNN (from scratch)" if name == "cnn" else "VGG16 (transfer learning)",
    )
    api_url = st.text_input("FastAPI server", value=os.getenv("IMAGE_CLASSIFIER_API", "http://localhost:8000")).strip().rstrip("/")
    st.caption("Start the FastAPI service before requesting a prediction.")

classify_tab, evaluation_tab = st.tabs(["Classify an image", "Model evaluation"])
with classify_tab:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded:
        image_bytes = uploaded.getvalue()
        st.image(image_bytes, caption=uploaded.name, width="stretch")
        if len(image_bytes) > 10 * 1024 * 1024:
            st.error("The image must be 10 MB or smaller.")
        elif st.button("Classify image", type="primary", use_container_width=True):
            try:
                with st.spinner(f"Running {model_name.upper()} prediction…"):
                    response = requests.post(
                        f"{api_url}/predict",
                        data={"model": model_name},
                        files={"image": (uploaded.name, image_bytes, uploaded.type or "application/octet-stream")},
                        timeout=180,
                    )
                if not response.ok:
                    try:
                        message = response.json().get("detail", response.text)
                    except ValueError:
                        message = response.text
                    st.error(f"Prediction failed ({response.status_code}): {message}")
                else:
                    result = response.json()
                    left, right = st.columns(2)
                    left.metric("Predicted class", result["predicted_class"].replace("_", " ").title())
                    right.metric("Confidence", f"{result['confidence_percent']:.2f}%")
                    st.progress(float(result["confidence"]))
                    with st.expander("Other likely classes"):
                        for prediction in result.get("top_predictions", []):
                            label = prediction["class"].replace("_", " ").title()
                            st.write(f"**{label}** — {prediction['confidence'] * 100:.2f}%")
            except requests.ConnectionError:
                st.error(f"Could not connect to {api_url}. Start the FastAPI backend and check the server address.")
            except requests.Timeout:
                st.error("The prediction took too long. Try again or use a smaller image.")
            except requests.RequestException as exc:
                st.error(f"Could not complete the prediction request: {exc}")
    else:
        st.info("Upload a scene image to get started.")

with evaluation_tab:
    metrics_path = RESULTS_DIR / "test_metrics.json"
    if not metrics_path.is_file():
        st.info("Train both models and run `python -m training.evaluate` to create the evaluation report.")
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.subheader("Held-out test accuracy")
        columns = st.columns(len(metrics))
        for column, (name, result) in zip(columns, metrics.items()):
            column.metric(name.upper(), f"{result['test_accuracy_percent']:.2f}%", f"{result['test_samples']} test images")

        st.subheader("Training and validation history")
        for name in ("cnn", "vgg16"):
            history_path = RESULTS_DIR / f"{name}_history.json"
            if not history_path.is_file():
                continue
            history = json.loads(history_path.read_text(encoding="utf-8"))
            st.markdown(f"**{name.upper()}**")
            loss_column, accuracy_column = st.columns(2)
            loss_column.caption("Loss by epoch")
            loss_column.line_chart({"Training loss": history["train_loss"], "Validation loss": history["val_loss"]})
            accuracy_column.caption("Accuracy by epoch")
            accuracy_column.line_chart({"Training accuracy (%)": history["train_accuracy"], "Validation accuracy (%)": history["val_accuracy"]})

        comparison_path = RESULTS_DIR / "plots" / "model_comparison.png"
        if comparison_path.is_file():
            st.subheader("CNN vs VGG16")
            st.image(str(comparison_path), width="stretch")

        st.subheader("Test confusion matrices")
        matrix_columns = st.columns(2)
        for column, name in zip(matrix_columns, ("cnn", "vgg16")):
            matrix_path = RESULTS_DIR / "confusion_matrices" / f"{name}_test.png"
            if matrix_path.is_file():
                column.image(str(matrix_path), caption=f"{name.upper()} test confusion matrix", width="stretch")

        st.subheader("Per-class scores")
        for name, result in metrics.items():
            with st.expander(name.upper()):
                rows = [{"Class": class_name, **scores} for class_name, scores in result["class_metrics"].items()]
                st.dataframe(rows, use_container_width=True, hide_index=True)
