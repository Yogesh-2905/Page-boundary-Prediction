"""Reusable XGBoost baseline utilities for Stage 5."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


FEATURE_COLUMNS = (
    "date_change",
    "provider_change",
    "page_number_reset",
    "header_change",
    "embedding_similarity",
)
TARGET_COLUMN = "actual_boundary_label"
IDENTITY_COLUMNS = ("document_id", "pdf_file", "pair_id", "page_a", "page_b")
PREDICTION_COLUMNS = IDENTITY_COLUMNS + (TARGET_COLUMN, "predicted_boundary_label", "predicted_boundary_probability")
RANDOM_SEED = 42

MODEL_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 50,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 1,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": 1,
    "tree_method": "hist",
    "device": "cpu",
}


@dataclass(frozen=True)
class FeatureDataset:
    records: list[dict[str, str]]
    features: np.ndarray
    target: np.ndarray


def load_feature_dataset(path: Path) -> FeatureDataset:
    """Load one feature split and separate identity, features, and target."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = (*IDENTITY_COLUMNS, *FEATURE_COLUMNS, TARGET_COLUMN)
        if reader.fieldnames is None or tuple(reader.fieldnames) != required:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        records = list(reader)

    features = np.asarray([[float(row[column]) for column in FEATURE_COLUMNS] for row in records], dtype=np.float32)
    target = np.asarray([int(row[TARGET_COLUMN]) for row in records], dtype=np.int32)
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite feature value found in {path}")
    if not np.isin(target, (0, 1)).all():
        raise ValueError(f"Target is not binary in {path}")
    return FeatureDataset(records, features, target)


def create_baseline_model() -> XGBClassifier:
    """Create the fixed, conservative, CPU-only baseline model."""

    return XGBClassifier(**MODEL_PARAMS)


def fit_baseline(dataset: FeatureDataset) -> XGBClassifier:
    model = create_baseline_model()
    model.fit(dataset.features, dataset.target)
    return model


def predict_dataset(model: XGBClassifier, dataset: FeatureDataset) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(model.predict(dataset.features), dtype=np.int32)
    probabilities = np.asarray(model.predict_proba(dataset.features)[:, 1], dtype=np.float64)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Predicted labels are not binary")
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0).all() and (probabilities <= 1).all()):
        raise ValueError("Predicted probabilities are invalid")
    return labels, probabilities


def evaluate_predictions(target: np.ndarray, labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(target, labels)),
        "precision": float(precision_score(target, labels, zero_division=0)),
        "recall": float(recall_score(target, labels, zero_division=0)),
        "f1": float(f1_score(target, labels, zero_division=0)),
        "confusion_matrix": confusion_matrix(target, labels, labels=[0, 1]).tolist(),
        "classification_report": classification_report(target, labels, labels=[0, 1], zero_division=0),
        "predicted_positive": int((labels == 1).sum()),
        "predicted_negative": int((labels == 0).sum()),
    }
    if len(np.unique(target)) == 2:
        result["roc_auc"] = float(roc_auc_score(target, probabilities))
    else:
        result["roc_auc"] = None
    return result


def prediction_rows(dataset: FeatureDataset, labels: np.ndarray, probabilities: np.ndarray) -> list[dict[str, object]]:
    output = []
    for record, label, probability in zip(dataset.records, labels, probabilities, strict=True):
        output.append(
            {
                **{column: record[column] for column in IDENTITY_COLUMNS},
                TARGET_COLUMN: int(record[TARGET_COLUMN]),
                "predicted_boundary_label": int(label),
                "predicted_boundary_probability": float(probability),
            }
        )
    return output
