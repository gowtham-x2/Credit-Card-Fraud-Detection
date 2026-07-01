from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATASET_PATH = DATA_DIR / "creditcard_sample.csv"
MODEL_PATH = MODEL_DIR / "fraud_model.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = REPORT_DIR / "confusion_matrix.png"
FEATURE_NAMES = ["time_step", "amount"] + [f"v{i}" for i in range(1, 11)]
TARGET_NAME = "is_fraud"
RANDOM_STATE = 42


def ensure_directories() -> None:
    for directory in (DATA_DIR, MODEL_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def generate_dataset(
    csv_path: Path = DATASET_PATH,
    n_samples: int = 8000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    ensure_directories()
    features, target = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_clusters_per_class=2,
        weights=[0.985, 0.015],
        flip_y=0.01,
        class_sep=1.6,
        random_state=random_state,
    )

    rng = np.random.default_rng(random_state)
    frame = pd.DataFrame(features, columns=[f"v{i}" for i in range(1, 11)])
    amount = rng.lognormal(mean=3.3, sigma=1.0, size=n_samples)
    amount += target * rng.lognormal(mean=5.0, sigma=0.7, size=n_samples)
    time_step = rng.integers(0, 172800, size=n_samples)

    frame.insert(0, "time_step", time_step)
    frame.insert(1, "amount", amount.round(2))
    frame[TARGET_NAME] = target
    frame.to_csv(csv_path, index=False)
    return frame


def load_or_create_dataset(csv_path: Path = DATASET_PATH) -> pd.DataFrame:
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return generate_dataset(csv_path=csv_path)


def _best_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5

    f1_scores = (2 * precision[:-1] * recall[:-1]) / (
        precision[:-1] + recall[:-1] + 1e-9
    )
    best_index = int(np.argmax(f1_scores))
    return float(thresholds[best_index])


def _plot_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Reds")
    ax.set_title("Fraud Detection Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], labels=["Legit", "Fraud"])
    ax.set_yticks([0, 1], labels=["Legit", "Fraud"])

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            ax.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color="black",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_save(
    csv_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    confusion_matrix_path: Path = CONFUSION_MATRIX_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ensure_directories()
    frame = load_or_create_dataset(csv_path)
    x = frame[FEATURE_NAMES]
    y = frame[TARGET_NAME]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(x_test)[:, 1]
    threshold = _best_threshold(y_test, probabilities)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(frame)),
        "fraud_rate": float(frame[TARGET_NAME].mean()),
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "classification_report": report,
    }

    artifact = {
        "pipeline": pipeline,
        "threshold": threshold,
        "feature_names": FEATURE_NAMES,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _plot_confusion_matrix(matrix, confusion_matrix_path)
    return artifact, metrics


def load_artifact(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    if not model_path.exists():
        train_and_save(model_path=model_path)
    return joblib.load(model_path)


def load_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    if not metrics_path.exists():
        train_and_save(metrics_path=metrics_path)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def predict_single(transaction: dict[str, float], artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    artifact = artifact or load_artifact()
    ordered_values = {feature: float(transaction[feature]) for feature in artifact["feature_names"]}
    frame = pd.DataFrame([ordered_values])
    probability = float(artifact["pipeline"].predict_proba(frame)[:, 1][0])
    is_fraud = int(probability >= artifact["threshold"])
    return {
        "fraud_probability": probability,
        "prediction": is_fraud,
        "label": "Fraudulent" if is_fraud else "Legitimate",
    }


def predict_batch(frame: pd.DataFrame, artifact: dict[str, Any] | None = None) -> pd.DataFrame:
    artifact = artifact or load_artifact()
    batch = frame.copy()
    probabilities = artifact["pipeline"].predict_proba(batch[artifact["feature_names"]])[:, 1]
    predictions = (probabilities >= artifact["threshold"]).astype(int)
    batch["fraud_probability"] = probabilities
    batch["prediction"] = predictions
    batch["label"] = np.where(predictions == 1, "Fraudulent", "Legitimate")
    return batch
