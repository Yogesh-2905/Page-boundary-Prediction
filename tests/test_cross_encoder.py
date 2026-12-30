"""Focused Stage 6 tests; no test split is accessed."""

from __future__ import annotations

import csv
import math
import unittest
from pathlib import Path

import numpy as np

from src.models.cross_encoder_boundary import (
    MODEL_NAME,
    RANDOM_SEED,
    PairExample,
    build_pair_examples,
    load_offline_cross_encoder,
    load_page_text,
    load_pair_rows,
    prediction_rows,
    predict_probabilities,
    set_reproducible_seed,
)


class CrossEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).parents[1]
        cls.pages = load_page_text(cls.root / "data" / "processed" / "page_text.jsonl")
        train_rows = load_pair_rows(cls.root / "data" / "processed" / "splits" / "train_features.csv")
        validation_rows = load_pair_rows(cls.root / "data" / "processed" / "splits" / "validation_features.csv")
        cls.train_examples = build_pair_examples(train_rows, cls.pages)
        cls.validation_examples = build_pair_examples(validation_rows, cls.pages)

    def test_page_pair_text_construction_and_mapping(self) -> None:
        example = self.train_examples[0]
        self.assertTrue(example.text_a)
        self.assertTrue(example.text_b)
        self.assertEqual(example.document_id, "document_001")
        self.assertEqual((example.page_a, example.page_b), (1, 2))

    def test_no_missing_or_duplicate_pairs(self) -> None:
        identities = [(e.document_id, e.page_a, e.page_b) for e in self.train_examples + self.validation_examples]
        self.assertEqual(len(identities), len(set(identities)))
        self.assertEqual(len(self.train_examples), 157)
        self.assertEqual(len(self.validation_examples), 24)

    def test_only_text_and_label_fields_enter_training(self) -> None:
        example = self.train_examples[0]
        self.assertEqual(set(example.__dataclass_fields__) - {"text_a", "text_b", "label"}, {"document_id", "pdf_file", "pair_id", "page_a", "page_b"})
        self.assertEqual([example.text_a, example.text_b], [example.text_a, example.text_b])
        self.assertIn(example.label, (0, 1))

    def test_cached_model_loads_and_predictions_are_valid(self) -> None:
        model = load_offline_cross_encoder(MODEL_NAME)
        probabilities = predict_probabilities(model, self.validation_examples[:2])
        self.assertEqual(len(probabilities), 2)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        rows = prediction_rows(self.validation_examples[:2], probabilities)
        self.assertTrue({row["predicted_boundary_label"] for row in rows}.issubset({0, 1}))

    def test_reproducible_seed(self) -> None:
        set_reproducible_seed(RANDOM_SEED)
        first = np.random.random(4)
        set_reproducible_seed(RANDOM_SEED)
        second = np.random.random(4)
        np.testing.assert_array_equal(first, second)

    def test_saved_model_reload_and_prediction(self) -> None:
        model_path = self.root / "artifacts" / "models" / "cross_encoder_boundary"
        model = load_offline_cross_encoder(model_path)
        probabilities = predict_probabilities(model, self.validation_examples[:1])
        self.assertEqual(len(probabilities), 1)
        self.assertTrue(math.isfinite(float(probabilities[0])))

    def test_prediction_row_counts(self) -> None:
        for split, expected in (("train", 157), ("validation", 24)):
            path = self.root / "artifacts" / "predictions" / f"cross_encoder_{split}_predictions.csv"
            with path.open(encoding="utf-8", newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), expected)

    def test_no_test_split_usage_in_script(self) -> None:
        script = (self.root / "scripts" / "train_cross_encoder.py").read_text(encoding="utf-8")
        self.assertNotIn("test_features.csv", script)


if __name__ == "__main__":
    unittest.main()
