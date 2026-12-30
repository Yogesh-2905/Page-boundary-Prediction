"""Reconstruct document-local medical visits from consecutive page boundaries."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PairKey = tuple[str, int, int]


@dataclass(frozen=True)
class PagePair:
    document_id: str
    page_a: int
    page_b: int
    actual_boundary: int

    @property
    def key(self) -> PairKey:
        return (self.document_id, self.page_a, self.page_b)


@dataclass(frozen=True)
class VisitSegment:
    document_id: str
    start_page: int
    end_page: int

    @property
    def page_count(self) -> int:
        return self.end_page - self.start_page + 1


@dataclass(frozen=True)
class PredictionCoverage:
    expected_pairs: int
    valid_predictions: int
    missing_pairs: tuple[PairKey, ...]
    duplicate_pairs: tuple[PairKey, ...]
    unexpected_pairs: tuple[PairKey, ...]
    invalid_pairs: tuple[PairKey, ...]

    @property
    def invalid_predictions(self) -> int:
        return len(self.missing_pairs) + len(self.invalid_pairs) + len(self.duplicate_pairs) + len(self.unexpected_pairs)

    @property
    def coverage(self) -> float:
        return self.valid_predictions / self.expected_pairs if self.expected_pairs else 0.0


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_reference_pairs(path: Path) -> list[PagePair]:
    rows = _read_rows(path)
    required = {"document_id", "page_a", "page_b", "actual_boundary_label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Missing reference columns in {path}")
    pairs: list[PagePair] = []
    seen: set[PairKey] = set()
    for row in rows:
        pair = PagePair(row["document_id"], int(row["page_a"]), int(row["page_b"]), int(row["actual_boundary_label"]))
        if pair.page_b != pair.page_a + 1:
            raise ValueError(f"Non-consecutive page pair: {pair.key}")
        if pair.actual_boundary not in (0, 1):
            raise ValueError(f"Non-binary actual label: {pair.key}")
        if pair.key in seen:
            raise ValueError(f"Duplicate reference pair: {pair.key}")
        seen.add(pair.key)
        pairs.append(pair)
    return pairs


def group_pairs_by_document(pairs: Iterable[PagePair]) -> dict[str, list[PagePair]]:
    grouped: dict[str, list[PagePair]] = {}
    for pair in pairs:
        grouped.setdefault(pair.document_id, []).append(pair)
    for document_id, document_pairs in grouped.items():
        grouped[document_id] = sorted(document_pairs, key=lambda pair: (pair.page_a, pair.page_b))
        expected_pages = list(range(grouped[document_id][0].page_a, grouped[document_id][-1].page_b + 1))
        actual_pages = [page for pair in grouped[document_id] for page in (pair.page_a,)]
        actual_pages.append(grouped[document_id][-1].page_b)
        if actual_pages[:-1] != expected_pages[:-1]:
            raise ValueError(f"Missing or disordered page pair in document {document_id}")
    return grouped


def load_prediction_map(path: Path, expected_keys: set[PairKey]) -> tuple[dict[PairKey, int], PredictionCoverage]:
    rows = _read_rows(path)
    required = {"document_id", "page_a", "page_b", "predicted_boundary_label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Missing prediction columns in {path}")
    prediction_map: dict[PairKey, int] = {}
    duplicate: list[PairKey] = []
    unexpected: list[PairKey] = []
    invalid: list[PairKey] = []
    for row in rows:
        key = (row["document_id"], int(row["page_a"]), int(row["page_b"]))
        if key not in expected_keys:
            unexpected.append(key)
            continue
        if key in prediction_map:
            duplicate.append(key)
            continue
        response_valid = row.get("response_valid", "True").strip().lower() == "true"
        raw_label = row.get("predicted_boundary_label", "").strip()
        try:
            label = int(raw_label)
        except ValueError:
            label = -1
        if not response_valid or label not in (0, 1):
            invalid.append(key)
            continue
        prediction_map[key] = label
    missing = sorted(expected_keys - set(prediction_map))
    coverage = PredictionCoverage(
        expected_pairs=len(expected_keys),
        valid_predictions=len(prediction_map),
        missing_pairs=tuple(missing),
        duplicate_pairs=tuple(duplicate),
        unexpected_pairs=tuple(unexpected),
        invalid_pairs=tuple(invalid),
    )
    return prediction_map, coverage


def reconstruct_document_segments(
    document_id: str,
    pairs: Iterable[PagePair],
    boundaries: dict[PairKey, int],
) -> list[VisitSegment]:
    ordered = sorted(pairs, key=lambda pair: (pair.page_a, pair.page_b))
    if not ordered:
        return []
    missing = [pair.key for pair in ordered if pair.key not in boundaries]
    if missing:
        raise ValueError(f"Missing predictions for document {document_id}: {missing}")
    current_start = ordered[0].page_a
    segments: list[VisitSegment] = []
    for pair in ordered:
        boundary = boundaries[pair.key]
        if boundary not in (0, 1):
            raise ValueError(f"Non-binary boundary for {pair.key}")
        if boundary == 1:
            segments.append(VisitSegment(document_id, current_start, pair.page_a))
            current_start = pair.page_b
    segments.append(VisitSegment(document_id, current_start, ordered[-1].page_b))
    return segments


def reconstruct_ground_truth(document_id: str, pairs: Iterable[PagePair]) -> list[VisitSegment]:
    return reconstruct_document_segments(
        document_id,
        pairs,
        {pair.key: pair.actual_boundary for pair in pairs},
    )
