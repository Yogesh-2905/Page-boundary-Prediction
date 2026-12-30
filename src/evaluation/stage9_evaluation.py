"""Stage 9 test inference, ensemble construction, and comparison helpers."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from src.evaluation.segmentation_metrics import aggregate_metrics, document_metrics
from src.evaluation.visit_reconstruction import (
    PairKey,
    group_pairs_by_document,
    load_prediction_map,
    load_reference_pairs,
    reconstruct_document_segments,
    reconstruct_ground_truth,
)


MODEL_ORDER = ("xgboost", "cross_encoder", "openai")
MODEL_LABELS = {
    "xgboost": "XGBoost",
    "cross_encoder": "Cross-Encoder",
    "openai": "OpenAI GPT-4o-mini",
}
ENSEMBLE_COLUMNS = (
    "document_id",
    "pdf_file",
    "pair_id",
    "page_a",
    "page_b",
    "actual_boundary_label",
    "predicted_boundary_label",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def row_key(row: dict[str, str]) -> PairKey:
    return (row["document_id"], int(row["page_a"]), int(row["page_b"]))


def _prediction_map(rows: list[dict[str, str]]) -> tuple[dict[PairKey, int], list[PairKey]]:
    result: dict[PairKey, int] = {}
    duplicates: list[PairKey] = []
    for row in rows:
        key = row_key(row)
        if key in result:
            duplicates.append(key)
            continue
        result[key] = int(row["predicted_boundary_label"])
    return result, duplicates


def build_ensemble_rows(
    reference_rows: list[dict[str, str]],
    model_rows: dict[str, list[dict[str, str]]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    maps: dict[str, dict[PairKey, int]] = {}
    duplicate_pairs: dict[str, list[PairKey]] = {}
    expected_keys = {row_key(row) for row in reference_rows}
    for model in MODEL_ORDER:
        if model not in model_rows:
            raise ValueError(f"Missing model rows for {model}")
        prediction_map, duplicates = _prediction_map(model_rows[model])
        maps[model] = prediction_map
        duplicate_pairs[model] = duplicates
        if set(prediction_map) != expected_keys:
            missing = sorted(expected_keys - set(prediction_map))
            unexpected = sorted(set(prediction_map) - expected_keys)
            raise ValueError(f"Prediction coverage mismatch for {model}: missing={missing}, unexpected={unexpected}")
        if duplicates:
            raise ValueError(f"Duplicate prediction pairs for {model}: {duplicates}")

    rows: list[dict[str, object]] = []
    patterns: Counter[str] = Counter()
    all_agree = 0
    disagreements = 0
    for reference in reference_rows:
        key = row_key(reference)
        votes = tuple(maps[model][key] for model in MODEL_ORDER)
        pattern = "".join(str(vote) for vote in votes)
        patterns[pattern] += 1
        if len(set(votes)) == 1:
            all_agree += 1
        else:
            disagreements += 1
        rows.append({
            "document_id": reference["document_id"],
            "pdf_file": reference.get("pdf_file", ""),
            "pair_id": reference["pair_id"],
            "page_a": int(reference["page_a"]),
            "page_b": int(reference["page_b"]),
            "actual_boundary_label": int(reference["actual_boundary_label"]),
            "predicted_boundary_label": int(sum(votes) >= 2),
        })
    return rows, {
        "pairs": len(rows),
        "all_models_agree": all_agree,
        "models_disagree": disagreements,
        "agreement_rate": all_agree / len(rows) if rows else 0.0,
        "vote_patterns": dict(sorted(patterns.items())),
    }


def write_rows(path: Path, rows: list[dict[str, object]], fieldnames: tuple[str, ...] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty prediction output: {path}")
    columns = fieldnames or tuple(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def validate_prediction_file(path: Path, reference_rows: list[dict[str, str]]) -> dict[str, object]:
    expected_keys = {row_key(row) for row in reference_rows}
    if not path.exists():
        return {"path": str(path), "exists": False, "valid": False, "reason": "missing"}
    rows = read_rows(path)
    try:
        keys = [row_key(row) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "path": str(path),
            "exists": True,
            "valid": False,
            "rows": len(rows),
            "expected_rows": len(reference_rows),
            "reason": "malformed_pair_fields",
            "error_type": type(exc).__name__,
        }
    duplicate_pairs = sorted({key for key in keys if keys.count(key) > 1})
    actual_labels = {row_key(row): int(row["actual_boundary_label"]) for row in reference_rows}
    label_mismatches = []
    for row in rows:
        key = row_key(row)
        raw_label = row.get("actual_boundary_label", "").strip()
        if raw_label:
            try:
                if int(raw_label) != actual_labels.get(key):
                    label_mismatches.append(list(key))
            except ValueError:
                label_mismatches.append(list(key))
    try:
        prediction_map, coverage = load_prediction_map(path, expected_keys)
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "path": str(path),
            "exists": True,
            "valid": False,
            "rows": len(rows),
            "expected_rows": len(reference_rows),
            "reason": "malformed_prediction_fields",
            "error_type": type(exc).__name__,
        }
    invalid = [list(key) for key in coverage.invalid_pairs]
    missing = [list(key) for key in coverage.missing_pairs]
    unexpected = [list(key) for key in coverage.unexpected_pairs]
    valid = not (duplicate_pairs or label_mismatches or invalid or missing or unexpected) and len(rows) == len(reference_rows)
    return {
        "path": str(path),
        "exists": True,
        "valid": valid,
        "rows": len(rows),
        "expected_rows": len(reference_rows),
        "duplicate_pairs": [list(key) for key in duplicate_pairs],
        "missing_pairs": missing,
        "unexpected_pairs": unexpected,
        "invalid_pairs": invalid,
        "label_mismatches": label_mismatches,
        "prediction_map_size": len(prediction_map),
    }


def evaluate_prediction_file(source_path: Path, prediction_path: Path) -> dict[str, object]:
    reference_pairs = load_reference_pairs(source_path)
    grouped = group_pairs_by_document(reference_pairs)
    expected_keys = {pair.key for pair in reference_pairs}
    prediction_map, coverage = load_prediction_map(prediction_path, expected_keys)
    per_document: dict[str, dict[str, object]] = {}
    incomplete_documents: dict[str, list[PairKey]] = {}
    for document_id, pairs in grouped.items():
        missing = sorted({pair.key for pair in pairs} - set(prediction_map))
        if missing:
            incomplete_documents[document_id] = missing
            continue
        reference_segments = reconstruct_ground_truth(document_id, pairs)
        predicted_segments = reconstruct_document_segments(document_id, pairs, prediction_map)
        per_document[document_id] = document_metrics(predicted_segments, reference_segments)
    aggregate = aggregate_metrics(per_document)
    counts = aggregate["boundary_exact"]["counts"]
    denominator_precision = counts["true_positive"] + counts["false_positive"]
    denominator_recall = counts["true_positive"] + counts["false_negative"]
    aggregate["boundary_precision"] = counts["true_positive"] / denominator_precision if denominator_precision else (1.0 if denominator_recall == 0 else 0.0)
    aggregate["boundary_recall"] = counts["true_positive"] / denominator_recall if denominator_recall else 1.0
    return {
        "source_rows": len(reference_pairs),
        "documents": len(grouped),
        "ground_truth_visits": sum(len(reconstruct_ground_truth(document_id, pairs)) for document_id, pairs in grouped.items()),
        "reconstructed_visits": sum(item["predicted_visits"] for item in per_document.values()),
        "prediction_coverage": {
            "expected_pairs": coverage.expected_pairs,
            "valid_predictions": coverage.valid_predictions,
            "coverage": coverage.coverage,
            "missing_pairs": [list(key) for key in coverage.missing_pairs],
            "duplicate_pairs": [list(key) for key in coverage.duplicate_pairs],
            "unexpected_pairs": [list(key) for key in coverage.unexpected_pairs],
            "invalid_pairs": [list(key) for key in coverage.invalid_pairs],
        },
        "incomplete_documents": {document: [list(key) for key in keys] for document, keys in incomplete_documents.items()},
        "aggregate": aggregate,
        "per_document": per_document,
    }
