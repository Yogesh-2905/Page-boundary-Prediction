"""Train and evaluate the Stage 5 XGBoost baseline on train/validation only."""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.xgboost_baseline import (  # noqa: E402
    FEATURE_COLUMNS,
    IDENTITY_COLUMNS,
    MODEL_PARAMS,
    PREDICTION_COLUMNS,
    RANDOM_SEED,
    TARGET_COLUMN,
    evaluate_predictions,
    fit_baseline,
    load_feature_dataset,
    prediction_rows,
    predict_dataset,
)


def _write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _format_metrics(metrics: dict[str, object]) -> list[str]:
    lines = [
        f"- Accuracy: {metrics['accuracy']:.6f}",
        f"- Precision: {metrics['precision']:.6f}",
        f"- Recall: {metrics['recall']:.6f}",
        f"- F1-score: {metrics['f1']:.6f}",
        f"- ROC-AUC: {metrics['roc_auc']:.6f}" if metrics["roc_auc"] is not None else "- ROC-AUC: unavailable (only one class)",
        f"- Predicted negative count: {metrics['predicted_negative']}",
        f"- Predicted positive count: {metrics['predicted_positive']}",
        f"- Confusion matrix [[TN, FP], [FN, TP]]: `{metrics['confusion_matrix']}`",
        "- Classification report:",
        "",
        "```text",
        str(metrics["classification_report"]).rstrip(),
        "```",
    ]
    return lines


def _write_report(path: Path, train, validation, train_metrics, validation_metrics, model, test_summary: str) -> None:
    train_distribution = Counter(int(value) for value in train.target)
    validation_distribution = Counter(int(value) for value in validation.target)
    train_gap = train_metrics["f1"] - validation_metrics["f1"]
    recommendation = "WARNING" if train_gap > 0.20 else "PASS"
    importance = dict(zip(FEATURE_COLUMNS, model.feature_importances_, strict=True))
    lines = [
        "# XGBoost Baseline Report", "", "## Model configuration", "",
        "- Estimator: `XGBClassifier`", f"- Random seed: {RANDOM_SEED}", "- Device: CPU", "- Objective: `binary:logistic`", "- Evaluation metric: `logloss`", "- Classification threshold: 0.5 (default; not tuned)", "- Class weighting: `scale_pos_weight=1.0`; the mild imbalance is reported without reweighting for a transparent baseline.", "",
        "| Parameter | Value |", "|---|---:|",
    ]
    for key, value in MODEL_PARAMS.items():
        lines.append(f"| `{key}` | `{value}` |")
    lines += ["", "## Features and data sizes", "", "- Features: `" + "`, `".join(FEATURE_COLUMNS) + "`", f"- Target: `{TARGET_COLUMN}`", f"- Training rows: {len(train.target)} (negative={train_distribution[0]}, positive={train_distribution[1]})", f"- Validation rows: {len(validation.target)} (negative={validation_distribution[0]}, positive={validation_distribution[1]})", "- Test feature file was not opened, loaded, evaluated, or used for tuning.", ""]
    lines += ["## Training performance", ""] + _format_metrics(train_metrics) + ["", "## Validation performance", ""] + _format_metrics(validation_metrics)
    lines += ["", "## Model-specific feature importance", "", "Feature importance is specific to this fitted XGBoost model and is not causal.", "", "| Feature | Importance |", "|---|---:|"]
    lines += [f"| `{feature}` | {float(value):.6f} |" for feature, value in importance.items()]
    lines += ["", "## Training versus validation", "", f"- F1 difference (training - validation): {train_gap:.6f}", "- Validation results are not final test performance.", "- The small validation set makes metrics uncertain; no hyperparameter search or threshold optimization was performed.", "", "## Artifact and leakage checks", "", "- Model and prediction artifacts were generated from training and validation data only.", "- Prediction files preserve identity columns and the target, adding only predicted label and probability.", "- No hidden metadata columns were used as model inputs.", f"- Focused tests: {test_summary}", "", "## Final recommendation", "", f"**{recommendation}**"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    processed_splits = PROJECT_ROOT / "data" / "processed" / "splits"
    train = load_feature_dataset(processed_splits / "train_features.csv")
    validation = load_feature_dataset(processed_splits / "validation_features.csv")
    if len(train.target) != 157 or len(validation.target) != 24:
        raise ValueError("Unexpected train or validation row count")

    model = fit_baseline(train)
    train_labels, train_probabilities = predict_dataset(model, train)
    validation_labels, validation_probabilities = predict_dataset(model, validation)
    train_metrics = evaluate_predictions(train.target, train_labels, train_probabilities)
    validation_metrics = evaluate_predictions(validation.target, validation_labels, validation_probabilities)

    model_path = PROJECT_ROOT / "artifacts" / "models" / "xgboost_baseline.json"
    train_prediction_path = PROJECT_ROOT / "artifacts" / "predictions" / "xgboost_train_predictions.csv"
    validation_prediction_path = PROJECT_ROOT / "artifacts" / "predictions" / "xgboost_validation_predictions.csv"
    output_paths = (model_path, train_prediction_path, validation_prediction_path)
    if any(path.exists() for path in output_paths):
        raise FileExistsError("Refusing to overwrite an existing Stage 5 artifact")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    _write_predictions(train_prediction_path, prediction_rows(train, train_labels, train_probabilities))
    _write_predictions(validation_prediction_path, prediction_rows(validation, validation_labels, validation_probabilities))
    _write_report(PROJECT_ROOT / "reports" / "xgboost_baseline_report.md", train, validation, train_metrics, validation_metrics, model, "Pending focused tests")

    print(f"model={model_path}")
    print(f"train_rows={len(train.target)} validation_rows={len(validation.target)}")
    print(f"train_metrics={train_metrics}")
    print(f"validation_metrics={validation_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
