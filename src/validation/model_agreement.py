"""Comparison of boundary predictions without using ground-truth labels."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

from src.evaluation.visit_reconstruction import PairKey

MODEL_ORDER = ("xgboost", "cross_encoder", "openai")


def _key(row: Mapping[str, str]) -> PairKey:
    return (row["document_id"], int(row["page_a"]), int(row["page_b"]))


def compare_model_predictions(
    model_rows: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, object]:
    """Return pair-level agreement records and reject incomplete alignment."""

    maps: dict[str, dict[PairKey, int]] = {}
    expected: set[PairKey] | None = None
    for model in MODEL_ORDER:
        if model not in model_rows:
            raise ValueError(f"Missing model predictions for {model}")
        current: dict[PairKey, int] = {}
        for row in model_rows[model]:
            pair = _key(row)
            if pair in current:
                raise ValueError(f"Duplicate model prediction: {model} {pair}")
            value = int(row["predicted_boundary_label"])
            if value not in (0, 1):
                raise ValueError(f"Invalid model prediction: {model} {pair}")
            current[pair] = value
        if expected is None:
            expected = set(current)
        elif set(current) != expected:
            raise ValueError(f"Model prediction coverage mismatch for {model}")
        maps[model] = current
    assert expected is not None
    records = []
    patterns: Counter[str] = Counter()
    for pair in sorted(expected):
        predictions = {model: maps[model][pair] for model in MODEL_ORDER}
        pattern = "".join(str(predictions[model]) for model in MODEL_ORDER)
        patterns[pattern] += 1
        if len(set(predictions.values())) > 1:
            records.append({
                "document_id": pair[0], "page_a": pair[1], "page_b": pair[2],
                "predictions": predictions,
                "agreement_type": "two_agree_one_disagrees" if len(set(predictions.values())) == 2 else "all_disagree",
            })
    return {
        "pairs": len(expected),
        "all_agree": sum(1 for pair in expected if len({maps[model][pair] for model in MODEL_ORDER}) == 1),
        "disagreements": len(records),
        "patterns": dict(sorted(patterns.items())),
        "records": records,
    }
