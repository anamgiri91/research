"""Segmented tabular neural-network training for crop and fertilizer tasks.

Research context:
    "Precision Farming in Nepal: A Machine Learning Perspective"

This script supports the crop recommendation and fertilizer recommendation
components of the research project. The original paper selected Decision Tree
models for these tabular tasks, while this script provides a documented neural
network baseline using scikit-learn's `MLPClassifier`.

Why an MLP is used here:
    Crop and fertilizer recommendation are classification tasks with structured
    numeric and categorical inputs. A Multi-Layer Perceptron (MLP) can learn
    non-linear relationships between soil nutrients, environmental factors,
    crop type, soil type, and the target recommendation class.

Supported datasets:
    crop                 -> Crop_recommendation.csv
    crop_nepal_filtered  -> filtered_data.csv
    fertilizer           -> Fertilizer Dataset.csv
"""

from __future__ import annotations

# =============================================================================
# Segment 1: Imports
# =============================================================================
# argparse provides a simple command-line interface.
# pathlib avoids hard-coded operating-system-specific path handling.
# joblib saves the trained preprocessing+model pipeline.
# pandas reads and cleans CSV datasets.
# scikit-learn provides preprocessing, train/test splitting, metrics, and MLP.
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# Segment 2: Project Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


# =============================================================================
# Segment 3: Dataset Registry
# =============================================================================
# A registry keeps every dataset's metadata in one place. This makes the script
# easier to reproduce and extend because file names, target columns, model size,
# and test-split settings are explicit.
DATASETS = {
    "crop": {
        "file": "Crop_recommendation.csv",
        "target": "label",
        "description": "Full crop recommendation dataset with 22 crop classes.",
        "hidden_layers": (128, 64, 32),
        "test_size": 0.20,
    },
    "crop_nepal_filtered": {
        "file": "filtered_data.csv",
        "target": "label",
        "description": "Nepal-filtered crop dataset with 17 crop classes.",
        "hidden_layers": (96, 48, 24),
        "test_size": 0.20,
    },
    "fertilizer": {
        "file": "Fertilizer Dataset.csv",
        "target": "Fertilizer Name",
        "description": "Fertilizer recommendation dataset with 7 fertilizer classes.",
        "hidden_layers": (64, 32),
        "test_size": 0.25,
    },
}


# =============================================================================
# Segment 4: CSV Cleaning
# =============================================================================
def clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names while preserving the original data values.

    Why this is necessary:
        The fertilizer CSV contains accidental spaces in headers such as
        `Humidity `. Stripping header whitespace prevents errors where the same
        feature is referred to by two slightly different names.
    """
    frame = frame.copy()
    frame.columns = [column.strip() for column in frame.columns]
    return frame


# =============================================================================
# Segment 5: Feature Type Detection
# =============================================================================
def split_feature_types(
    frame: pd.DataFrame,
    target: str,
) -> tuple[list[str], list[str]]:
    """Separate numeric and categorical features.

    Why separate preprocessing is used:
        Neural networks work with numbers. Numeric columns should be scaled,
        while categorical columns such as `Soil Type` and `Crop Type` must be
        converted into numeric indicator columns using one-hot encoding.
    """
    feature_columns = [column for column in frame.columns if column != target]
    numeric_columns = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(frame[column])
    ]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]
    return numeric_columns, categorical_columns


# =============================================================================
# Segment 6: Preprocessing and Model Pipeline
# =============================================================================
def build_pipeline(frame: pd.DataFrame, target: str, hidden_layers: tuple[int, ...]) -> Pipeline:
    """Build one reproducible preprocessing + neural-network pipeline.

    Why `Pipeline` is used:
        The exact preprocessing fitted on the training data is saved together
        with the model. This prevents mismatches during prediction and makes the
        experiment easier to reproduce.

    Why `StandardScaler` is used:
        Features such as rainfall, nutrient values, pH, and temperature have
        different numeric ranges. Scaling improves MLP training stability.

    Why `OneHotEncoder` is used:
        Soil type and crop type are categories. One-hot encoding lets the MLP
        use them without imposing a fake numeric order.

    Why ReLU + Adam are used:
        ReLU is a standard non-linear activation for hidden layers. Adam adapts
        learning rates during training and is reliable for MLP baselines.
    """
    numeric_columns, categorical_columns = split_feature_types(frame, target)

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ]
    )

    classifier = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=0.0005,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=800,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier),
        ]
    )


# =============================================================================
# Segment 7: Training and Evaluation
# =============================================================================
def train_dataset(dataset_name: str) -> dict[str, object]:
    """Train one tabular neural-network model and save model/report artifacts."""
    config = DATASETS[dataset_name]
    csv_path = PROJECT_ROOT / config["file"]
    target = config["target"].strip()

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    frame = clean_columns(pd.read_csv(csv_path))

    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' was not found in {csv_path.name}.")

    x = frame.drop(columns=[target])
    y = frame[target]

    # Stratification keeps the class proportions similar in train and test
    # splits, which is important for fair classification evaluation.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=config["test_size"],
        random_state=42,
        stratify=y,
    )

    pipeline = build_pipeline(frame, target, config["hidden_layers"])
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0, output_dict=True)
    text_report = classification_report(y_test, predictions, zero_division=0)

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    model_path = MODELS_DIR / f"{dataset_name}_mlp_model.joblib"
    report_path = REPORTS_DIR / f"{dataset_name}_mlp_report.json"
    joblib.dump(pipeline, model_path)

    result = {
        "dataset": dataset_name,
        "description": config["description"],
        "csv_file": config["file"],
        "target": target,
        "rows": int(len(frame)),
        "features": list(x.columns),
        "classes": sorted(map(str, y.unique())),
        "class_count": int(y.nunique()),
        "test_size": config["test_size"],
        "hidden_layers": config["hidden_layers"],
        "accuracy": float(accuracy),
        "model_path": str(model_path),
        "classification_report": report,
    }

    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Dataset: {dataset_name}")
    print(f"Description: {config['description']}")
    print(f"Rows: {len(frame)}")
    print(f"Features: {list(x.columns)}")
    print(f"Classes: {y.nunique()}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved report: {report_path}")
    print()
    print(text_report)

    return result


# =============================================================================
# Segment 8: Command-Line Interface
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train tabular neural-network baselines for crop/fertilizer recommendation."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        default="crop",
        help="Which dataset to train.",
    )
    args = parser.parse_args()
    train_dataset(args.dataset)


if __name__ == "__main__":
    main()
