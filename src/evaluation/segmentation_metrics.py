"""Document-local segmentation metrics for reconstructed medical visits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.evaluation.visit_reconstruction import VisitSegment


@dataclass(frozen=True)
class BoundaryCounts:
    true_positive: int
    false_positive: int
    false_negative: int

    @property
    def f1(self) -> float:
        denominator = 2 * self.true_positive + self.false_positive + self.false_negative
        if denominator == 0:
            return 1.0
        return 2 * self.true_positive / denominator


def boundary_positions(segments: Iterable[VisitSegment]) -> list[int]:
    ordered = sorted(segments, key=lambda segment: segment.start_page)
    return [segment.start_page for segment in ordered[1:]]


def match_boundary_counts(predicted: Iterable[int], reference: Iterable[int], tolerance: int = 0) -> BoundaryCounts:
    if tolerance < 0:
        raise ValueError("Boundary tolerance must be non-negative")
    predicted_values = sorted(predicted)
    reference_values = sorted(reference)
    matched_reference: set[int] = set()
    true_positive = 0
    for predicted_value in predicted_values:
        candidates = [
            (abs(predicted_value - reference_value), index, reference_value)
            for index, reference_value in enumerate(reference_values)
            if index not in matched_reference and abs(predicted_value - reference_value) <= tolerance
        ]
        if candidates:
            _, index, _ = min(candidates)
            matched_reference.add(index)
            true_positive += 1
    return BoundaryCounts(true_positive, len(predicted_values) - true_positive, len(reference_values) - true_positive)


def boundary_f1(predicted: Iterable[int], reference: Iterable[int], tolerance: int = 0) -> float:
    return match_boundary_counts(predicted, reference, tolerance).f1


def _page_labels(segments: Iterable[VisitSegment]) -> tuple[list[int], list[int]]:
    ordered = sorted(segments, key=lambda segment: segment.start_page)
    if not ordered:
        return [], []
    pages = list(range(ordered[0].start_page, ordered[-1].end_page + 1))
    labels: list[int] = []
    for page in pages:
        segment = next((index for index, item in enumerate(ordered) if item.start_page <= page <= item.end_page), None)
        if segment is None:
            raise ValueError(f"Segment coverage gap at page {page}")
        labels.append(segment)
    return pages, labels


def _boundary_after_pages(segments: Iterable[VisitSegment]) -> set[int]:
    return {segment.start_page - 1 for segment in sorted(segments, key=lambda segment: segment.start_page)[1:]}


def pk_score(predicted: Iterable[VisitSegment], reference: Iterable[VisitSegment]) -> float | None:
    pages, reference_labels = _page_labels(reference)
    _, predicted_labels = _page_labels(predicted)
    if len(pages) < 2 or len(predicted_labels) != len(reference_labels):
        return None
    window = len(pages) // (2 * max(1, len(list(reference))))
    if window < 1:
        return None
    disagreements = 0
    total = len(pages) - window
    reference_boundaries = _boundary_after_pages(reference)
    predicted_boundaries = _boundary_after_pages(predicted)
    for index in range(total):
        reference_same = not any(boundary in range(index, index + window) for boundary in reference_boundaries)
        predicted_same = not any(boundary in range(index, index + window) for boundary in predicted_boundaries)
        disagreements += int(reference_same != predicted_same)
    return disagreements / total if total else None


def window_diff(predicted: Iterable[VisitSegment], reference: Iterable[VisitSegment]) -> float | None:
    pages, reference_labels = _page_labels(reference)
    _, predicted_labels = _page_labels(predicted)
    if len(pages) < 2 or len(predicted_labels) != len(reference_labels):
        return None
    window = len(pages) // (2 * max(1, len(list(reference))))
    if window < 1:
        return None
    reference_boundaries = _boundary_after_pages(reference)
    predicted_boundaries = _boundary_after_pages(predicted)
    disagreements = 0
    total = len(pages) - window
    for index in range(total):
        reference_count = sum(boundary in range(index, index + window) for boundary in reference_boundaries)
        predicted_count = sum(boundary in range(index, index + window) for boundary in predicted_boundaries)
        disagreements += int(reference_count != predicted_count)
    return disagreements / total if total else None


def pairwise_f1(predicted: Iterable[VisitSegment], reference: Iterable[VisitSegment]) -> float | None:
    pages, reference_labels = _page_labels(reference)
    _, predicted_labels = _page_labels(predicted)
    if len(pages) < 2 or len(predicted_labels) != len(reference_labels):
        return None
    true_positive = false_positive = false_negative = 0
    for left in range(len(pages)):
        for right in range(left + 1, len(pages)):
            reference_same = reference_labels[left] == reference_labels[right]
            predicted_same = predicted_labels[left] == predicted_labels[right]
            true_positive += int(reference_same and predicted_same)
            false_positive += int(not reference_same and predicted_same)
            false_negative += int(reference_same and not predicted_same)
    denominator = 2 * true_positive + false_positive + false_negative
    return 2 * true_positive / denominator if denominator else None


def adjusted_rand_index(predicted: Iterable[VisitSegment], reference: Iterable[VisitSegment]) -> float | None:
    _, reference_labels = _page_labels(reference)
    _, predicted_labels = _page_labels(predicted)
    if len(reference_labels) < 2 or len(reference_labels) != len(predicted_labels):
        return None
    return float(adjusted_rand_score(reference_labels, predicted_labels))


def visit_exact_match(predicted: Iterable[VisitSegment], reference: Iterable[VisitSegment]) -> dict[str, int | float]:
    predicted_ranges = {(segment.start_page, segment.end_page) for segment in predicted}
    reference_ranges = {(segment.start_page, segment.end_page) for segment in reference}
    correct = len(predicted_ranges & reference_ranges)
    total = len(reference_ranges)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else None}


def document_metrics(predicted: Iterable[VisitSegment], reference: Iterable[VisitSegment]) -> dict[str, object]:
    predicted_list = list(predicted)
    reference_list = list(reference)
    exact_counts = match_boundary_counts(boundary_positions(predicted_list), boundary_positions(reference_list), 0)
    tolerant_counts = match_boundary_counts(boundary_positions(predicted_list), boundary_positions(reference_list), 1)
    exact_visit = visit_exact_match(predicted_list, reference_list)
    return {
        "page_count": sum(segment.page_count for segment in reference_list),
        "ground_truth_visits": len(reference_list),
        "predicted_visits": len(predicted_list),
        "boundary_exact": {"counts": exact_counts.__dict__, "f1": exact_counts.f1},
        "boundary_tolerance_1": {"counts": tolerant_counts.__dict__, "f1": tolerant_counts.f1},
        "pk": pk_score(predicted_list, reference_list),
        "window_diff": window_diff(predicted_list, reference_list),
        "pairwise_f1": pairwise_f1(predicted_list, reference_list),
        "ari": adjusted_rand_index(predicted_list, reference_list),
        "visit_exact_match": exact_visit,
    }


def aggregate_metrics(per_document: dict[str, dict[str, object]]) -> dict[str, object]:
    exact_tp = sum(item["boundary_exact"]["counts"]["true_positive"] for item in per_document.values())
    exact_fp = sum(item["boundary_exact"]["counts"]["false_positive"] for item in per_document.values())
    exact_fn = sum(item["boundary_exact"]["counts"]["false_negative"] for item in per_document.values())
    tolerance_tp = sum(item["boundary_tolerance_1"]["counts"]["true_positive"] for item in per_document.values())
    tolerance_fp = sum(item["boundary_tolerance_1"]["counts"]["false_positive"] for item in per_document.values())
    tolerance_fn = sum(item["boundary_tolerance_1"]["counts"]["false_negative"] for item in per_document.values())
    exact = BoundaryCounts(exact_tp, exact_fp, exact_fn)
    tolerant = BoundaryCounts(tolerance_tp, tolerance_fp, tolerance_fn)

    def macro(name: str) -> float | None:
        values = [float(item[name]) for item in per_document.values() if item[name] is not None]
        return float(np.mean(values)) if values else None

    visit_correct = sum(item["visit_exact_match"]["correct"] for item in per_document.values())
    visit_total = sum(item["visit_exact_match"]["total"] for item in per_document.values())
    return {
        "documents_evaluated": len(per_document),
        "boundary_exact": {"counts": exact.__dict__, "f1": exact.f1},
        "boundary_tolerance_1": {"counts": tolerant.__dict__, "f1": tolerant.f1},
        "pk": macro("pk"),
        "window_diff": macro("window_diff"),
        "pairwise_f1": macro("pairwise_f1"),
        "ari": macro("ari"),
        "visit_exact_match": {"correct": visit_correct, "total": visit_total, "accuracy": visit_correct / visit_total if visit_total else None},
        "aggregation": "Boundary F1 uses micro counts across documents; Pk, WindowDiff, pairwise F1 and ARI are macro averages over documents with defined values; visit accuracy is pooled exact range matches.",
    }
