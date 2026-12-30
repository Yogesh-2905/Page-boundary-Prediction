"""Stage 10B validation pipeline with visit-scoped model disagreement context."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

from src.evaluation.visit_reconstruction import PagePair, PairKey, VisitSegment, group_pairs_by_document, reconstruct_document_segments
from src.validation.model_agreement import MODEL_ORDER, compare_model_predictions
from src.validation.rule_validator import validate_boundaries, validate_visit
from src.validation.validation_pipeline import combine_decision, load_prediction_map_from_rows, sanitize_page_text


def _pairs_without_labels(rows: Sequence[Mapping[str, str]]) -> list[PagePair]:
    return [PagePair(row["document_id"], int(row["page_a"]), int(row["page_b"]), 0) for row in rows]


def _pair_key(row: Mapping[str, str]) -> PairKey:
    return (row["document_id"], int(row["page_a"]), int(row["page_b"]))


def _ensemble_and_agreement(model_rows: Mapping[str, Sequence[Mapping[str, str]]]) -> tuple[dict[PairKey, int], dict[str, object]]:
    agreement = compare_model_predictions({model: model_rows[model] for model in MODEL_ORDER})
    expected = {_pair_key(row) for row in model_rows[MODEL_ORDER[0]]}
    ensemble: dict[PairKey, int] = {}
    maps = {model: {_pair_key(row): int(row["predicted_boundary_label"]) for row in model_rows[model]} for model in MODEL_ORDER}
    for pair in expected:
        ensemble[pair] = int(sum(maps[model][pair] for model in MODEL_ORDER) >= 2)
    supplied, error = load_prediction_map_from_rows(model_rows["ensemble"], expected)
    if error or supplied != ensemble:
        raise ValueError("Existing ensemble predictions do not match the fixed majority rule")
    pair_records = []
    for pair in sorted(expected):
        predictions = {model: maps[model][pair] for model in MODEL_ORDER}
        all_agree = len(set(predictions.values())) == 1
        pair_records.append({
            "document_id": pair[0],
            "page_a": pair[1],
            "page_b": pair[2],
            "predictions": predictions,
            "majority_ensemble": ensemble[pair],
            "all_models_agree": all_agree,
            "agreement_type": "all_models_agree" if all_agree else "two_to_one_disagreement",
        })
    agreement["pair_records"] = pair_records
    agreement["ensemble_verified"] = True
    return ensemble, agreement


def disagreement_context_for_visit(
    agreement: Mapping[str, object],
    document_id: str,
    segment: VisitSegment,
    ensemble: Mapping[PairKey, int],
) -> list[dict[str, object]]:
    """Return only pair records touching this visit or its immediate boundaries."""

    relevant: list[dict[str, object]] = []
    for record in agreement["pair_records"]:
        if record["document_id"] != document_id:
            continue
        page_a, page_b = int(record["page_a"]), int(record["page_b"])
        if page_b < segment.start_page - 1 or page_a > segment.end_page:
            continue
        relevant.append({
            "page_a": page_a,
            "page_b": page_b,
            "predictions": dict(record["predictions"]),
            "majority_ensemble": record["majority_ensemble"],
            "all_models_agree": record["all_models_agree"],
            "agreement_type": record["agreement_type"],
        })
    return relevant


def validate_split_stage10b(
    reference_rows: Sequence[Mapping[str, str]],
    model_rows: Mapping[str, Sequence[Mapping[str, str]]],
    pages: Mapping[tuple[str, int], str],
    *,
    judge: Callable[[str, Sequence[str], Sequence[Mapping[str, object]]], dict[str, object]] | None = None,
) -> dict[str, object]:
    ensemble, agreement = _ensemble_and_agreement(model_rows)
    pairs = _pairs_without_labels(reference_rows)
    grouped = group_pairs_by_document(pairs)
    visits: list[dict[str, object]] = []
    for document_id, document_pairs in grouped.items():
        segments = reconstruct_document_segments(document_id, document_pairs, ensemble)
        boundary_findings = validate_boundaries(document_id, segments, pages)
        for index, segment in enumerate(segments):
            findings = validate_visit(segment, pages)
            local_boundary_findings = [] if index == 0 else [
                item for item in boundary_findings if f"boundary_before_page={segment.start_page}" in item.evidence
            ]
            all_findings = findings + local_boundary_findings
            text = "\n\n".join(sanitize_page_text(pages.get((document_id, page), "")) for page in range(segment.start_page, segment.end_page + 1))
            adjacent = []
            if index > 0:
                adjacent.append(sanitize_page_text(pages.get((document_id, segments[index - 1].end_page), "")))
            if index + 1 < len(segments):
                adjacent.append(sanitize_page_text(pages.get((document_id, segments[index + 1].start_page), "")))
            disagreement = disagreement_context_for_visit(agreement, document_id, segment, ensemble)
            judge_result = judge(text, adjacent, disagreement) if judge else None
            decision = combine_decision(all_findings, judge_result)
            visits.append({
                "document_id": document_id,
                "start_page": segment.start_page,
                "end_page": segment.end_page,
                "page_count": segment.page_count,
                "model_disagreement_evidence": disagreement,
                **decision,
            })
    return {"agreement": agreement, "visits": visits, "visit_count": len(visits)}
