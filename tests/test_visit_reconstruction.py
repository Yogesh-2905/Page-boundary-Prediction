"""Unit tests for document-local visit reconstruction and prediction coverage."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.evaluation.visit_reconstruction import (
    PagePair,
    group_pairs_by_document,
    load_prediction_map,
    reconstruct_document_segments,
    reconstruct_ground_truth,
)


def pair(document: str, page_a: int, page_b: int, boundary: int) -> PagePair:
    return PagePair(document, page_a, page_b, boundary)


class VisitReconstructionTests(unittest.TestCase):
    def test_boundary_zero_continues_current_visit(self) -> None:
        pairs = [pair("d", 1, 2, 0), pair("d", 2, 3, 0)]
        segments = reconstruct_ground_truth("d", pairs)
        self.assertEqual([(item.start_page, item.end_page) for item in segments], [(1, 3)])

    def test_boundary_one_starts_page_b_visit(self) -> None:
        pairs = [pair("d", 1, 2, 1), pair("d", 2, 3, 0)]
        segments = reconstruct_ground_truth("d", pairs)
        self.assertEqual([(item.start_page, item.end_page) for item in segments], [(1, 1), (2, 3)])

    def test_multiple_visits_in_one_document(self) -> None:
        pairs = [pair("d", 1, 2, 0), pair("d", 2, 3, 1), pair("d", 3, 4, 0), pair("d", 4, 5, 1)]
        segments = reconstruct_ground_truth("d", pairs)
        self.assertEqual([(item.start_page, item.end_page) for item in segments], [(1, 2), (3, 4), (5, 5)])

    def test_single_page_document_has_one_visit(self) -> None:
        self.assertEqual(reconstruct_ground_truth("d", []), [])
        segments = reconstruct_document_segments("d", [pair("d", 1, 2, 0)], {("d", 1, 2): 0})
        self.assertEqual([(item.start_page, item.end_page) for item in segments], [(1, 2)])

    def test_documents_never_merge(self) -> None:
        grouped = group_pairs_by_document([pair("b", 1, 2, 0), pair("a", 1, 2, 1)])
        self.assertEqual(set(grouped), {"a", "b"})
        self.assertEqual(len(grouped["a"]), 1)

    def test_page_order_is_normalized(self) -> None:
        grouped = group_pairs_by_document([pair("d", 2, 3, 0), pair("d", 1, 2, 1)])
        self.assertEqual([(item.page_a, item.page_b) for item in grouped["d"]], [(1, 2), (2, 3)])

    def test_duplicate_or_missing_reference_pairs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            group_pairs_by_document([pair("d", 1, 2, 0), pair("d", 1, 2, 1)])
        with self.assertRaises(ValueError):
            group_pairs_by_document([pair("d", 1, 2, 0), pair("d", 3, 4, 1)])

    def test_incomplete_predictions_are_rejected_for_reconstruction(self) -> None:
        pairs = [pair("d", 1, 2, 0), pair("d", 2, 3, 1)]
        with self.assertRaises(ValueError):
            reconstruct_document_segments("d", pairs, {("d", 1, 2): 0})

    def test_prediction_coverage_reports_missing_invalid_and_duplicate(self) -> None:
        expected = {("d", 1, 2), ("d", 2, 3)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["document_id", "page_a", "page_b", "predicted_boundary_label", "response_valid"])
                writer.writeheader()
                writer.writerow({"document_id": "d", "page_a": 1, "page_b": 2, "predicted_boundary_label": 0, "response_valid": "True"})
                writer.writerow({"document_id": "d", "page_a": 1, "page_b": 2, "predicted_boundary_label": 1, "response_valid": "True"})
                writer.writerow({"document_id": "d", "page_a": 2, "page_b": 3, "predicted_boundary_label": "", "response_valid": "False"})
            prediction_map, coverage = load_prediction_map(path, expected)
        self.assertEqual(prediction_map, {("d", 1, 2): 0})
        self.assertEqual(coverage.valid_predictions, 1)
        self.assertEqual(coverage.missing_pairs, (("d", 2, 3),))
        self.assertEqual(coverage.duplicate_pairs, (("d", 1, 2),))
        self.assertEqual(coverage.invalid_pairs, (("d", 2, 3),))

    def test_evaluation_script_isolated_from_test_split(self) -> None:
        script = Path(__file__).parents[1] / "scripts" / "evaluate_visit_segmentation.py"
        content = script.read_text(encoding="utf-8")
        self.assertNotIn("test_features.csv", content)
        self.assertNotIn("run_openai_baseline", content)


if __name__ == "__main__":
    unittest.main()
