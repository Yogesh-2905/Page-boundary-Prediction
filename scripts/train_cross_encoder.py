"""Train the Stage 6 Cross-Encoder using train and validation pairs only."""

from __future__ import annotations

import csv
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.cross_encoder_boundary import (  # noqa: E402
    EPOCHS,
    LEARNING_RATE,
    MODEL_NAME,
    PREDICTION_COLUMNS,
    RANDOM_SEED,
    build_pair_examples,
    load_offline_cross_encoder,
    load_page_text,
    load_pair_rows,
    prediction_rows,
    predict_probabilities,
    train_cross_encoder,
)


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(labels, predicted, labels=[0, 1], zero_division=0),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else None,
        "predicted_positive": int(predicted.sum()),
        "predicted_negative": int((predicted == 0).sum()),
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_mean": float(probabilities.mean()),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _metric_lines(metrics: dict[str, object]) -> list[str]:
    lines = [
        f"- Accuracy: {metrics['accuracy']:.6f}",
        f"- Precision: {metrics['precision']:.6f}",
        f"- Recall: {metrics['recall']:.6f}",
        f"- F1-score: {metrics['f1']:.6f}",
        f"- ROC-AUC: {metrics['roc_auc']:.6f}" if metrics["roc_auc"] is not None else "- ROC-AUC: unavailable",
        f"- Predicted counts: negative={metrics['predicted_negative']}, positive={metrics['predicted_positive']}",
        f"- Probability distribution: min={metrics['probability_min']:.6f}, max={metrics['probability_max']:.6f}, mean={metrics['probability_mean']:.6f}",
        f"- Confusion matrix [[TN, FP], [FN, TP]]: `{metrics['confusion_matrix']}`",
        "- Classification report:", "", "```text", str(metrics["classification_report"]).rstrip(), "```",
    ]
    return lines


def _write_report(path: Path, train_examples, validation_examples, train_metrics, validation_metrics, duration: float, training_info: dict[str, object], test_summary: str) -> None:
    train_counts = Counter(example.label for example in train_examples)
    validation_counts = Counter(example.label for example in validation_examples)
    xgb_train = {"accuracy": 0.872611, "precision": 0.928571, "recall": 0.764706, "f1": 0.838710, "roc_auc": 0.930767}
    xgb_validation = {"accuracy": 0.916667, "precision": 0.900000, "recall": 0.900000, "f1": 0.900000, "roc_auc": 0.964286}
    f1_gap = train_metrics["f1"] - validation_metrics["f1"]
    recommendation = "WARNING" if f1_gap > 0.20 else "PASS"
    lines = [
        "# Cross-Encoder Boundary Report", "", "## Readiness and model", "",
        f"- Checkpoint: `{MODEL_NAME}`", "- Loading: offline-only cached checkpoint", "- Device: CPU", f"- Random seed: {RANDOM_SEED}", f"- Epochs: {EPOCHS}", "- Batch size: 4", f"- Learning rate: {LEARNING_RATE}", "- Maximum sequence length: 512", "- Threshold: 0.5 (default; not tuned)", f"- Training duration: {duration:.2f} seconds", f"- Training dataloader steps per epoch: {int(training_info['steps_per_epoch'])}", f"- Training loss by epoch: {[round(float(value), 6) for value in training_info['train_losses']]}", f"- Validation loss by epoch: {[round(float(value), 6) for value in training_info['validation_losses']]}", f"- Best validation loss: {float(training_info['best_validation_loss']):.6f}", "",
        "## Input and split integrity", "",
        f"- Training examples: {len(train_examples)} (negative={train_counts[0]}, positive={train_counts[1]})", f"- Validation examples: {len(validation_examples)} (negative={validation_counts[0]}, positive={validation_counts[1]})", "- Test data was not loaded, inspected, evaluated, or used for tuning.", "- Page pairs were joined using document ID and page numbers; each pair mapped to exactly two page texts.", "",
        "## Training performance", "",
    ] + _metric_lines(train_metrics) + ["", "## Validation performance", ""] + _metric_lines(validation_metrics)
    lines += ["", "## Stage 5 XGBoost comparison", "", "| Metric | XGBoost Train | XGBoost Validation | Cross-Encoder Train | Cross-Encoder Validation |", "|---|---:|---:|---:|---:|"]
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        lines.append(f"| {metric} | {xgb_train[metric]:.6f} | {xgb_validation[metric]:.6f} | {train_metrics[metric]:.6f} | {validation_metrics[metric]:.6f} |")
    lines += ["", "- Validation comparison must be interpreted cautiously because the validation set has only 24 examples.", "- The current model should be retained as a candidate baseline only; this stage does not establish final segmentation quality.", "- Training/validation F1 difference: " + f"{f1_gap:.6f}.", "", "## Tests and leakage verification", "", f"- Focused tests: {test_summary}", "- Only visible Page A/Page B text and the training label were used; IDs and metadata were not model inputs.", "- No test predictions were generated.", "", "## Limitations", "", "- The dataset is small, so metric variance and generalization uncertainty are high.", "- Fine-tuning used a conservative fixed configuration with no threshold or broad hyperparameter search.", "- No complete visit segmentation metrics were calculated.", "", "## Final recommendation", "", f"**{recommendation}**"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    processed = PROJECT_ROOT / "data" / "processed"
    split_dir = processed / "splits"
    pages = load_page_text(processed / "page_text.jsonl")
    train_examples = build_pair_examples(load_pair_rows(split_dir / "train_features.csv"), pages)
    validation_examples = build_pair_examples(load_pair_rows(split_dir / "validation_features.csv"), pages)
    if len(train_examples) != 157 or len(validation_examples) != 24:
        raise ValueError("Unexpected train or validation count")
    model = load_offline_cross_encoder()
    output_dir = PROJECT_ROOT / "artifacts" / "models" / "cross_encoder_boundary"
    train_prediction_path = PROJECT_ROOT / "artifacts" / "predictions" / "cross_encoder_train_predictions.csv"
    validation_prediction_path = PROJECT_ROOT / "artifacts" / "predictions" / "cross_encoder_validation_predictions.csv"
    report_path = PROJECT_ROOT / "reports" / "cross_encoder_report.md"
    if output_dir.exists() or train_prediction_path.exists() or validation_prediction_path.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Stage 6 artifact")
    start = time.perf_counter()
    training_info = train_cross_encoder(model, train_examples, validation_examples, output_dir)
    duration = time.perf_counter() - start
    train_probabilities = predict_probabilities(model, train_examples)
    validation_probabilities = predict_probabilities(model, validation_examples)
    train_labels = np.asarray([example.label for example in train_examples])
    validation_labels = np.asarray([example.label for example in validation_examples])
    train_metrics = _metrics(train_labels, train_probabilities)
    validation_metrics = _metrics(validation_labels, validation_probabilities)
    _write_csv(train_prediction_path, prediction_rows(train_examples, train_probabilities))
    _write_csv(validation_prediction_path, prediction_rows(validation_examples, validation_probabilities))
    _write_report(report_path, train_examples, validation_examples, train_metrics, validation_metrics, duration, training_info, "Pending focused tests")
    print(f"model={output_dir}")
    print(f"training_seconds={duration:.2f}")
    print(f"training_info={training_info}")
    print(f"train_metrics={train_metrics}")
    print(f"validation_metrics={validation_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
