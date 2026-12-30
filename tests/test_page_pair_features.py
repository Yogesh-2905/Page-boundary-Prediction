"""Focused tests for Stage 4B page-pair feature engineering."""

from __future__ import annotations

import csv
import math
import unittest
from pathlib import Path

import torch

from src.feature_engineering.page_pair_features import (
    FEATURE_COLUMNS,
    PageText,
    cosine_similarity,
    date_change,
    extract_encounter_date,
    extract_header,
    extract_printed_page_number,
    extract_provider,
    generate_feature_rows,
    header_change,
    page_number_reset,
    provider_change,
)


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        return torch.tensor([[float(len(text)), 1.0, 0.0] for text in texts])


class PagePairFeatureTests(unittest.TestCase):
    def test_pair_construction_and_label_association(self) -> None:
        pages = {
            ("document_001", 1): PageText("document_001", "a.pdf", 1, "Visit Date: 01/01/2025\nProvider: Dr. A\nPage 1"),
            ("document_001", 2): PageText("document_001", "a.pdf", 2, "Visit Date: 02/01/2025\nProvider: Dr. B\nPage 1"),
        }
        pairs = [{"document_id": "document_001", "pdf_file": "a.pdf", "pair_id": "p", "page_a": "1", "page_b": "2", "actual_boundary_label": "1"}]
        rows = generate_feature_rows(pairs, pages, FakeEmbeddingModel())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["actual_boundary_label"], 1)
        self.assertEqual((rows[0]["page_a"], rows[0]["page_b"]), (1, 2))

    def test_date_change_detection(self) -> None:
        self.assertEqual(extract_encounter_date("Visit Date:\n01/01/2025"), "2025-01-01")
        self.assertEqual(date_change("Visit Date:\n01/01/2025", "Visit Date: 02/01/2025"), 1)
        self.assertEqual(date_change("Visit Date:\n01/01/2025", "Narrative mentions 02/01/2025"), 0)

    def test_provider_change_detection(self) -> None:
        self.assertEqual(provider_change("Provider:\nDr. A", "Provider: Dr. B"), 1)
        self.assertEqual(provider_change("Provider:\nDr. A", "Clinical note without provider"), 0)

    def test_page_number_reset_detection(self) -> None:
        self.assertEqual(extract_printed_page_number("Page 4"), 4)
        self.assertEqual(page_number_reset("Page 4", "Page 1"), 1)
        self.assertEqual(page_number_reset("Page 1", "Page 2"), 0)

    def test_header_comparison_and_missing_header(self) -> None:
        self.assertEqual(header_change("Division of Cardiology, Address\nENCOUNTER NOTE", "Division of Cardiology, Other Address\nENCOUNTER NOTE"), 0)
        self.assertEqual(header_change("Division of Cardiology", "Division of Neurology"), 1)
        self.assertEqual(extract_header(""), None)
        self.assertEqual(header_change("", "Division of Neurology"), 0)

    def test_embedding_similarity(self) -> None:
        value = cosine_similarity([1.0, 0.0], [1.0, 0.0])
        self.assertEqual(value, 1.0)
        self.assertTrue(math.isfinite(value))
        self.assertTrue(-1.0 <= value <= 1.0)

    def test_split_counts_and_no_document_overlap(self) -> None:
        root = Path(__file__).parents[1]
        split_docs = {}
        expected = {"train": 22, "validation": 4, "test": 4}
        for split, count in expected.items():
            with (root / "data" / "splits" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            docs = {row["document_id"] for row in rows}
            self.assertEqual(len(docs), count)
            for document in docs:
                self.assertNotIn(document, split_docs)
                split_docs[document] = split
        self.assertEqual(len(split_docs), 30)

    def test_feature_schema_and_values(self) -> None:
        pages = {
            ("d", 1): PageText("d", "d.pdf", 1, "Page 1"),
            ("d", 2): PageText("d", "d.pdf", 2, "Page 2"),
        }
        pairs = [{"document_id": "d", "pdf_file": "d.pdf", "pair_id": "p", "page_a": "1", "page_b": "2", "actual_boundary_label": "0"}]
        row = generate_feature_rows(pairs, pages, FakeEmbeddingModel())[0]
        self.assertEqual(set(FEATURE_COLUMNS), {"date_change", "provider_change", "page_number_reset", "header_change", "embedding_similarity"})
        self.assertTrue(all(row[feature] is not None for feature in FEATURE_COLUMNS))
        self.assertTrue(all(row[feature] in (0, 1) for feature in FEATURE_COLUMNS[:4]))
        self.assertTrue(math.isfinite(row["embedding_similarity"]))
        self.assertTrue(-1.0 <= row["embedding_similarity"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
