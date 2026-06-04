"""Streamlit app for plant disease prediction.

This app is the demonstration interface for the CNN-based plant disease
prediction component of the research project "Precision Farming in Nepal: A
Machine Learning Perspective."
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "trained_plant_disease_model.keras"
LABELS_PATH = PROJECT_ROOT / "plant_disease_labels.json"
APP_IMAGE_PATH = PROJECT_ROOT / "photoforapp.jpg"
IMAGE_SIZE = (128, 128)


@st.cache_resource
def load_model() -> tf.keras.Model:
    """Load the trained CNN once so Streamlit does not reload it every click."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run `python trainingcode.py` "
            "or download the trained model before starting the app."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def load_class_names() -> list[str]:
    """Load the class labels generated during training."""
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Label file not found: {LABELS_PATH}. Run `python trainingcode.py` first."
        )
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def model_prediction(uploaded_image) -> tuple[str, float]:
    """Predict the disease class and confidence for one uploaded leaf image."""
    model = load_model()
    class_names = load_class_names()

    image = tf.keras.preprocessing.image.load_img(uploaded_image, target_size=IMAGE_SIZE)
    image_array = tf.keras.preprocessing.image.img_to_array(image)
    image_batch = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_batch, verbose=0)[0]
    result_index = int(np.argmax(probabilities))
    confidence = float(probabilities[result_index])

    return class_names[result_index], confidence


def render_home_page() -> None:
    """Render research context and app purpose."""
    st.header("Plant Disease Identifier for Precision Farming in Nepal")

    if APP_IMAGE_PATH.exists():
        st.image(str(APP_IMAGE_PATH), use_column_width=True)

    st.markdown(
        """
        This app demonstrates the plant disease prediction component of
        **Precision Farming in Nepal: A Machine Learning Perspective**.

        The CNN model classifies plant leaf images into disease categories so
        farmers, students, and researchers can receive fast decision support.
        This disease classifier is one part of a larger system that also
        includes crop recommendation and fertilizer recommendation.
        """
    )


def render_prediction_page() -> None:
    """Render the image upload and prediction workflow."""
    st.header("Identify Your Plant's Disease")

    uploaded_image = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png", "bmp"],
    )

    if uploaded_image is None:
        st.info("Upload a clear leaf image to run disease prediction.")
        return

    st.image(uploaded_image, caption="Uploaded leaf image", use_column_width=True)

    if st.button("Predict Disease"):
        with st.spinner("Analyzing the leaf image..."):
            predicted_class, confidence = model_prediction(uploaded_image)

        st.success(f"Predicted class: {predicted_class}")
        st.write(f"Confidence: {confidence:.2%}")


def main() -> None:
    st.set_page_config(
        page_title="Plant Disease Identifier",
        layout="centered",
    )

    st.sidebar.title("Dashboard")
    app_mode = st.sidebar.selectbox(
        "Page",
        ["Home", "Identify your Plant's Disease"],
    )

    if app_mode == "Home":
        render_home_page()
    else:
        render_prediction_page()


if __name__ == "__main__":
    main()
