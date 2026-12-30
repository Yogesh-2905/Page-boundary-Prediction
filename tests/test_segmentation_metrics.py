"""Small manually calculable tests for document-local segmentation metrics."""

from __future__ import annotations

import unittest

from src.evaluation.segmentation_metrics import (
    adjusted_rand_index,
    aggregate_metrics,
    boundary_f1,
    document_metrics,
    match_boundary_counts,
    pairwise_f1,
    pk_score,
    visit_exact_match,
    window_diff,
)
from src.evaluation.visit_reconstruction import VisitSegment


def segments(*ranges: tuple[int, int]) -> list[VisitSegment]:
    return [VisitSegment("d", start, end) for start, end in ranges]


class SegmentationMetricTests(unittest.TestCase):
    def test_exact_boundary_f1(self) -> None:
        self.assertEqual(boundary_f1([3], [3]), 1.0)
        self.assertEqual(boundary_f1([3], [4]), 0.0)

    def test_tolerance_matching_is_one_to_one(self) -> None:
        counts = match_boundary_counts([3, 4], [4], tolerance=1)
        self.assertEqual((counts.true_positive, counts.false_positive, counts.false_negative), (1, 1, 0))
        self.assertAlmostEqual(boundary_f1([3, 4], [4], tolerance=1), 2 / 3)

    def test_pk_and_window_diff_for_identical_segmentation(self) -> None:
        reference = segments((1, 2), (3, 6))
        self.assertEqual(pk_score(reference, reference), 0.0)
        self.assertEqual(window_diff(reference, reference), 0.0)

    def test_pairwise_f1_and_ari_for_identical_segmentation(self) -> None:
        reference = segments((1, 2), (3, 4))
        self.assertEqual(pairwise_f1(reference, reference), 1.0)
        self.assertEqual(adjusted_rand_index(reference, reference), 1.0)

    def test_visit_exact_match_requires_complete_range(self) -> None:
        reference = segments((1, 2), (3, 4))
        self.assertEqual(visit_exact_match(segments((1, 2), (3, 4)), reference)["accuracy"], 1.0)
        self.assertEqual(visit_exact_match(segments((1, 3), (4, 4)), reference)["accuracy"], 0.0)

    def test_empty_and_short_edge_cases(self) -> None:
        self.assertEqual(boundary_f1([], []), 1.0)
        self.assertIsNone(pk_score([], []))
        self.assertIsNone(window_diff([], []))
        self.assertIsNone(pairwise_f1([], []))
        self.assertIsNone(adjusted_rand_index([], []))
        self.assertIsNone(visit_exact_match([], [])["accuracy"])

    def test_document_metrics_and_aggregate_do_not_concatenate_documents(self) -> None:
        first = document_metrics(segments((1, 2), (3, 4)), segments((1, 2), (3, 4)))
        second = document_metrics(segments((1, 3)), segments((1, 3)))
        aggregate = aggregate_metrics({"doc_a": first, "doc_b": second})
        self.assertEqual(aggregate["documents_evaluated"], 2)
        self.assertEqual(aggregate["visit_exact_match"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
