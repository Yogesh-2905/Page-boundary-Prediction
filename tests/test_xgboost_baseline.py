"""Focused Stage 5 tests; intentionally no test-split access."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.models.xgboost_baseline import (
    FEATURE_COLUMNS,
    MODEL_PARAMS,
    TARGET_COLUMN,
    FeatureDataset,
    create_baseline_model,
    fit_baseline,
    load_feature_dataset,
    prediction_rows,
    predict_dataset,
)


def synthetic_dataset() -> FeatureDataset:
    features = np.asarray([[0, 0, 0, 0, 0.1], [0, 1, 0, 1, 0.2], [1, 1, 0, 1, 0.8], [1, 0, 0, 1, 0.9], [0, 0, 0, 0, 0.3], [1, 1, 0, 1, 0.7]], dtype=np.float32)
    target = np.asarray([0, 0, 1, 1, 0, 1], dtype=np.int32)
    records = [{"document_id": "d", "pdf_file": "d.pdf", "pair_id": f"p{i}", "page_a": str(i), "page_b": str(i + 1), TARGET_COLUMN: str(int(label))} for i, label in enumerate(target)]
    return FeatureDataset(records, features, target)


class XGBoostBaselineTests(unittest.TestCase):
    def test_correct_feature_selection_and_target_separation(self) -> None:
        self.assertEqual(FEATURE_COLUMNS, ("date_change", "provider_change", "page_number_reset", "header_change", "embedding_similarity"))
        self.assertEqual(TARGET_COLUMN, "actual_boundary_label")
        self.assertNotIn(TARGET_COLUMN, FEATURE_COLUMNS)

    def test_successful_model_training(self) -> None:
        model = fit_baseline(synthetic_dataset())
        self.assertTrue(hasattr(model, "get_booster"))

    def test_reproducibility_same_seed(self) -> None:
        dataset = synthetic_dataset()
        labels_a, probabilities_a = predict_dataset(fit_baseline(dataset), dataset)
        labels_b, probabilities_b = predict_dataset(fit_baseline(dataset), dataset)
        np.testing.assert_array_equal(labels_a, labels_b)
        np.testing.assert_allclose(probabilities_a, probabilities_b)

    def test_predictions_and_probabilities_are_valid(self) -> None:
        labels, probabilities = predict_dataset(fit_baseline(synthetic_dataset()), synthetic_dataset())
        self.assertTrue(set(labels.tolist()).issubset({0, 1}))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_no_test_data_usage_in_training_script(self) -> None:
        script = (Path(__file__).parents[1] / "scripts" / "train_xgboost_baseline.py").read_text(encoding="utf-8")
        self.assertNotIn("test_features.csv", script)

    def test_prediction_row_counts_and_saved_model(self) -> None:
        root = Path(__file__).parents[1]
        train_path = root / "artifacts" / "predictions" / "xgboost_train_predictions.csv"
        validation_path = root / "artifacts" / "predictions" / "xgboost_validation_predictions.csv"
        model_path = root / "artifacts" / "models" / "xgboost_baseline.json"
        self.assertTrue(train_path.exists())
        self.assertTrue(validation_path.exists())
        self.assertTrue(model_path.exists())
        with train_path.open(encoding="utf-8", newline="") as handle:
            train_rows = list(csv.DictReader(handle))
        with validation_path.open(encoding="utf-8", newline="") as handle:
            validation_rows = list(csv.DictReader(handle))
        self.assertEqual(len(train_rows), 157)
        self.assertEqual(len(validation_rows), 24)
        model = create_baseline_model()
        model.load_model(model_path)
        train = load_feature_dataset(root / "data" / "processed" / "splits" / "train_features.csv")
        labels, probabilities = predict_dataset(model, train)
        self.assertEqual(len(labels), 157)
        self.assertEqual(len(probabilities), 157)
        self.assertTrue(math.isfinite(float(probabilities[0])))

    def test_prediction_rows_preserve_target(self) -> None:
        dataset = synthetic_dataset()
        model = fit_baseline(dataset)
        labels, probabilities = predict_dataset(model, dataset)
        rows = prediction_rows(dataset, labels, probabilities)
        self.assertEqual([int(row[TARGET_COLUMN]) for row in rows], dataset.target.tolist())
        self.assertIn("predicted_boundary_label", rows[0])
        self.assertIn("predicted_boundary_probability", rows[0])


if __name__ == "__main__":
    unittest.main()
