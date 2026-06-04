"""Plant disease CNN for the Precision Farming in Nepal research project.

The paper describes three ML components:

1. Crop recommendation
2. Fertilizer recommendation
3. Plant disease prediction with a Convolutional Neural Network

This script implements the third component using the structure from the
`plantdisease.ipynb` sample, but makes it project-ready:

- no Kaggle-only hard-coded paths
- supports `train/valid` datasets or one-folder-per-class datasets
- saves the trained model and labels
- can train the custom CNN from the paper workflow
- can optionally train a VGG16 transfer-learning comparison model

Expected dataset layouts:

    plant_disease_dataset/
      train/
        Tomato___Late_blight/
        Tomato___healthy/
      valid/
        Tomato___Late_blight/
        Tomato___healthy/

or:

    plant_disease_dataset/
      Tomato___Late_blight/
      Tomato___healthy/
      Potato___Early_blight/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_IMAGE_SIZE = (224, 224)
DEFAULT_BATCH_SIZE = 64

PAPER_CONTEXT = {
    "paper": "Precision Farming in Nepal: A Machine Learning Perspective",
    "journal": "International Journal of Environmental & Agriculture Research",
    "issue": "Vol. 10, Issue 12, December 2024",
    "disease_model": "Convolutional Neural Network (CNN)",
    "tabular_models_from_paper": {
        "crop_recommendation": "Decision Tree",
        "fertilizer_recommendation": "Decision Tree",
    },
    "reported_result": "All models achieved over 95% accuracy in the paper.",
}


def find_dataset_root(data_dir: Optional[Path]) -> Path:
    candidates = []
    if data_dir is not None:
        candidates.append(data_dir)
    candidates.extend(
        [
            PROJECT_ROOT / "plant_disease_dataset",
            PROJECT_ROOT / "PlantVillage",
            PROJECT_ROOT / "New Plant Diseases Dataset(Augmented)",
            PROJECT_ROOT
            / "New Plant Diseases Dataset(Augmented)"
            / "New Plant Diseases Dataset(Augmented)",
            Path("/kaggle/input/new-plant-diseases-dataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"),
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    checked = "\n".join(f"- {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        "No plant disease image dataset was found. Add the dataset to "
        "`plant_disease_dataset/` or pass `--data-dir`.\n\nChecked:\n"
        f"{checked}"
    )


def resolve_train_valid_dirs(data_dir: Path) -> tuple[Path, Path | None]:
    train_names = ("train", "Train", "training", "Training")
    valid_names = ("valid", "Valid", "validation", "Validation", "val", "Val", "test", "Test")

    train_dir = next((data_dir / name for name in train_names if (data_dir / name).is_dir()), None)
    valid_dir = next((data_dir / name for name in valid_names if (data_dir / name).is_dir()), None)

    if train_dir is not None:
        return train_dir, valid_dir

    class_dirs = [path for path in data_dir.iterdir() if path.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class folders were found in {data_dir}.")

    return data_dir, None


def load_datasets(
    data_dir: Path,
    image_size: tuple[int, int],
    batch_size: int,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    train_dir, valid_dir = resolve_train_valid_dirs(data_dir)

    if valid_dir is not None:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=image_size,
            batch_size=batch_size,
            label_mode="categorical",
            shuffle=True,
            seed=42,
        )
        valid_ds = tf.keras.utils.image_dataset_from_directory(
            valid_dir,
            image_size=image_size,
            batch_size=batch_size,
            label_mode="categorical",
            shuffle=False,
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=image_size,
            batch_size=batch_size,
            label_mode="categorical",
        )
        valid_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="validation",
            seed=42,
            image_size=image_size,
            batch_size=batch_size,
            label_mode="categorical",
            shuffle=False,
        )

    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    valid_ds = valid_ds.cache().prefetch(buffer_size=autotune)
    return train_ds, valid_ds, class_names


def build_project_cnn(class_count: int, image_size: tuple[int, int]) -> tf.keras.Model:
    regularizer = keras.regularizers.l2(0.001)
    model = models.Sequential(
        [
            layers.Input(shape=(image_size[0], image_size[1], 3)),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(64, (3, 3), activation="relu", kernel_regularizer=regularizer),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(
                128,
                (3, 3),
                activation="relu",
                padding="same",
                kernel_regularizer=regularizer,
            ),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            layers.Conv2D(
                128,
                (3, 3),
                activation="relu",
                padding="same",
                kernel_regularizer=regularizer,
            ),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(
                256,
                (3, 3),
                activation="relu",
                padding="same",
                kernel_regularizer=regularizer,
            ),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(
                128,
                (3, 3),
                activation="relu",
                padding="same",
                kernel_regularizer=regularizer,
            ),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(
                64,
                (3, 3),
                activation="relu",
                padding="same",
                kernel_regularizer=regularizer,
            ),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(class_count, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")],
    )
    return model


def build_vgg16_model(class_count: int, image_size: tuple[int, int]) -> tf.keras.Model:
    inputs = keras.Input(shape=(image_size[0], image_size[1], 3))
    x = layers.Rescaling(1.0 / 255)(inputs)
    base_model = keras.applications.VGG16(
        include_top=False,
        weights="imagenet",
        input_tensor=x,
    )
    base_model.trainable = False

    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="vgg16_disease_transfer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")],
    )
    return model


def callbacks_for(model_name: str) -> list[tf.keras.callbacks.Callback]:
    MODELS_DIR.mkdir(exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=1e-5,
            patience=10,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=MODELS_DIR / f"{model_name}.best.keras",
            monitor="val_loss",
            save_best_only=True,
        ),
    ]


def train_one_model(
    model: tf.keras.Model,
    model_name: str,
    train_ds: tf.data.Dataset,
    valid_ds: tf.data.Dataset,
    epochs: int,
) -> dict[str, float]:
    history = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=epochs,
        callbacks=callbacks_for(model_name),
        shuffle=True,
    )

    model_path = MODELS_DIR / f"{model_name}.keras"
    model.save(model_path)

    return {
        "model": model_name,
        "model_path": str(model_path),
        "train_accuracy": float(history.history["accuracy"][-1]),
        "validation_accuracy": float(history.history["val_accuracy"][-1]),
        "train_precision": float(history.history["precision"][-1]),
        "validation_precision": float(history.history["val_precision"][-1]),
        "train_recall": float(history.history["recall"][-1]),
        "validation_recall": float(history.history["val_recall"][-1]),
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
    }


def train(
    data_dir: Optional[Path],
    image_size: tuple[int, int],
    batch_size: int,
    epochs: int,
    include_vgg16: bool,
) -> None:
    dataset_root = find_dataset_root(data_dir)
    train_ds, valid_ds, class_names = load_datasets(dataset_root, image_size, batch_size)
    MODELS_DIR.mkdir(exist_ok=True)
    labels_path = MODELS_DIR / "plant_disease_labels.txt"
    labels_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")

    print(f"Research context: {PAPER_CONTEXT['paper']}")
    print(f"Dataset root: {dataset_root}")
    print(f"Classes: {len(class_names)}")
    print(f"Saved labels: {labels_path}")

    results = []
    project_cnn = build_project_cnn(len(class_names), image_size)
    project_cnn.summary()
    results.append(train_one_model(project_cnn, "plant_disease_project_cnn", train_ds, valid_ds, epochs))

    if include_vgg16:
        vgg16 = build_vgg16_model(len(class_names), image_size)
        vgg16.summary()
        results.append(train_one_model(vgg16, "plant_disease_vgg16_transfer", train_ds, valid_ds, epochs))

    results_path = MODELS_DIR / "plant_disease_training_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results: {results_path}")
    for result in results:
        print(
            f"{result['model']}: val_accuracy={result['validation_accuracy']:.4f}, "
            f"val_precision={result['validation_precision']:.4f}, "
            f"val_recall={result['validation_recall']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the plant disease CNN for the Precision Farming in Nepal project."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Plant disease image dataset root. If omitted, common project paths are checked.",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--image-size", type=int, nargs=2, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument(
        "--include-vgg16",
        action="store_true",
        help="Also train the VGG16 transfer-learning comparison from the sample notebook.",
    )
    args = parser.parse_args()

    train(args.data_dir, tuple(args.image_size), args.batch_size, args.epochs, args.include_vgg16)


if __name__ == "__main__":
    main()
