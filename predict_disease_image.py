"""Predict plant disease for one leaf image using the retrained CNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "trained_plant_disease_model.keras"
DEFAULT_LABELS_PATH = PROJECT_ROOT / "plant_disease_labels.json"
DEFAULT_IMAGE_SIZE = (128, 128)


def load_labels(labels_path: Path) -> list[str]:
    """Read class labels in the exact order used by the model output layer."""
    return json.loads(labels_path.read_text(encoding="utf-8"))


def predict(
    image_path: Path,
    model_path: Path,
    labels_path: Path,
    image_size: tuple[int, int],
) -> None:
    """Load the trained model and classify a single leaf image."""
    model = tf.keras.models.load_model(model_path)
    labels = load_labels(labels_path)

    image = tf.keras.utils.load_img(image_path, target_size=image_size)
    image_array = tf.keras.utils.img_to_array(image)
    image_batch = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_batch, verbose=0)[0]
    best_index = int(np.argmax(probabilities))

    print(f"Prediction: {labels[best_index]}")
    print(f"Confidence: {probabilities[best_index]:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict plant disease from a leaf image.")
    parser.add_argument("image", type=Path, help="Path to the leaf image.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--image-size", type=int, nargs=2, default=DEFAULT_IMAGE_SIZE)
    args = parser.parse_args()

    predict(args.image, args.model, args.labels, tuple(args.image_size))


if __name__ == "__main__":
    main()
