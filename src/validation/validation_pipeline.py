"""Combine rule findings, model agreement, and optional LLM judgments."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Mapping, Sequence

from src.evaluation.stage9_evaluation import read_rows
from src.evaluation.visit_reconstruction import PagePair, PairKey, VisitSegment, group_pairs_by_document, reconstruct_document_segments
from src.validation.model_agreement import MODEL_ORDER, compare_model_predictions
from src.validation.rule_validator import ValidationFinding, validate_boundaries, validate_visit


def _pairs_without_labels(rows: Sequence[Mapping[str, str]]) -> list[PagePair]:
    return [PagePair(row["document_id"], int(row["page_a"]), int(row["page_b"]), 0) for row in rows]


_FORBIDDEN_LINE = re.compile(
    r"^\s*(?:patient|patient\s+name|mrn|dob|sex|encounter\s*id|visit\s*(?:number|no)|start\s*page|end\s*page|total\s*visits?)\s*:",
    re.IGNORECASE,
)


def sanitize_page_text(text: str) -> str:
    """Remove identity, ground-truth, and physical-page metadata before validation."""

    kept: list[str] = []
    skip_next = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if skip_next:
            skip_next = False
            if line and ":" not in line:
                continue
        if _FORBIDDEN_LINE.match(line) or re.search(r"\bpage\s+\d+\s*$", line, re.IGNORECASE):
            skip_next = line.endswith(":")
            continue
        if (
            re.search(r"\b(?:encounter\s+id|mrn|dob|patient\s+name)\s*[:#]", line, re.IGNORECASE)
            or re.search(r"\|\s*mrn\s*:", line, re.IGNORECASE)
            or re.search(r"\bpatient\s+is\s+(?:a|an)\s+\d{1,3}-year-old", line, re.IGNORECASE)
            or re.search(r"\bconfidential\s+patient\s+record\b", line, re.IGNORECASE)
        ):
            continue
        kept.append(raw_line)
    return "\n".join(kept).strip()


def _segments_for_rows(rows: Sequence[Mapping[str, str]], prediction_rows: Sequence[Mapping[str, str]]) -> dict[str, list[VisitSegment]]:
    pairs = _pairs_without_labels(rows)
    grouped = group_pairs_by_document(pairs)
    expected = {pair.key for pair in pairs}
    pred_map, coverage = load_prediction_map_from_rows(prediction_rows, expected)
    if coverage:
        raise ValueError(f"Incomplete prediction rows: {coverage}")
    return {document: reconstruct_document_segments(document, document_pairs, pred_map) for document, document_pairs in grouped.items()}


def load_prediction_map_from_rows(rows: Sequence[Mapping[str, str]], expected: set[PairKey]) -> tuple[dict[PairKey, int], str | None]:
    result: dict[PairKey, int] = {}
    for row in rows:
        key = (row["document_id"], int(row["page_a"]), int(row["page_b"]))
        if key not in expected or key in result:
            return {}, "unexpected_or_duplicate_pair"
        value = int(row["predicted_boundary_label"])
        if value not in (0, 1):
            return {}, "invalid_prediction"
        result[key] = value
    if set(result) != expected:
        return {}, "missing_pair"
    return result, None


def combine_decision(findings: Sequence[ValidationFinding], judge: Mapping[str, object] | None = None) -> dict[str, object]:
    evidence = [finding.as_dict() for finding in findings]
    if judge:
        evidence.append({"source": "llm_judge", **dict(judge)})
    requires_review = bool(findings) or bool(judge and judge.get("human_review_required"))
    if judge and judge.get("validation_status") == "VALIDATION_INCONCLUSIVE":
        status = "VALIDATION_INCONCLUSIVE"
    elif requires_review:
        status = "REVIEW_REQUIRED"
    else:
        status = "PASS"
    return {"status": status, "human_review_required": requires_review, "evidence": evidence}


def validate_split(
    reference_rows: Sequence[Mapping[str, str]],
    model_rows: Mapping[str, Sequence[Mapping[str, str]]],
    pages: Mapping[tuple[str, int], str],
    *,
    judge: Callable[[str, Sequence[str]], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Validate ensemble-reconstructed visits; reference labels are ignored."""

    agreement = compare_model_predictions({model: model_rows[model] for model in MODEL_ORDER})
    expected_pairs = {(row["document_id"], int(row["page_a"]), int(row["page_b"])) for row in model_rows[MODEL_ORDER[0]]}
    ensemble_map: dict[PairKey, int] = {}
    for pair in expected_pairs:
        ensemble_map[pair] = int(sum(int(next(row["predicted_boundary_label"] for row in model_rows[model] if (row["document_id"], int(row["page_a"]), int(row["page_b"])) == pair)) for model in MODEL_ORDER) >= 2)
    supplied_ensemble = model_rows.get("ensemble")
    if supplied_ensemble is not None:
        supplied_map, error = load_prediction_map_from_rows(supplied_ensemble, expected_pairs)
        if error or supplied_map != ensemble_map:
            raise ValueError("Existing ensemble predictions do not match the fixed majority rule")
        agreement["ensemble_verified"] = True
    else:
        agreement["ensemble_verified"] = False
    pairs = _pairs_without_labels(reference_rows)
    grouped = group_pairs_by_document(pairs)
    visits: list[dict[str, object]] = []
    for document_id, document_pairs in grouped.items():
        segments = reconstruct_document_segments(document_id, document_pairs, ensemble_map)
        boundary_findings = validate_boundaries(document_id, segments, pages)
        for index, segment in enumerate(segments):
            findings = validate_visit(segment, pages)
            if index == 0:
                local_boundary_findings = []
            else:
                local_boundary_findings = [item for item in boundary_findings if f"boundary_before_page={segment.start_page}" in item.evidence]
            all_findings = findings + local_boundary_findings
            text = "\n\n".join(sanitize_page_text(pages.get((document_id, page), "")) for page in range(segment.start_page, segment.end_page + 1))
            adjacent = []
            if index > 0:
                adjacent.append(sanitize_page_text(pages.get((document_id, segments[index - 1].end_page), "")))
            if index + 1 < len(segments):
                adjacent.append(sanitize_page_text(pages.get((document_id, segments[index + 1].start_page), "")))
            judge_result = judge(text, adjacent) if judge else None
            decision = combine_decision(all_findings, judge_result)
            visits.append({"document_id": document_id, "start_page": segment.start_page, "end_page": segment.end_page, "page_count": segment.page_count, **decision})
    return {"agreement": agreement, "visits": visits, "visit_count": len(visits)}


def load_split_model_rows(root: Path, split: str) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    allowed = ("document_id", "pdf_file", "pair_id", "page_a", "page_b", "predicted_boundary_label")
    ensemble_rows = read_rows(root / "artifacts" / "predictions" / f"ensemble_{split}_predictions.csv")
    ensemble_rows = [{key: row[key] for key in allowed} for row in ensemble_rows]
    reference = [
        {key: row[key] for key in ("document_id", "pdf_file", "pair_id", "page_a", "page_b")}
        for row in ensemble_rows
    ]
    rows = {
        model: [{key: row[key] for key in allowed} for row in read_rows(root / "artifacts" / "predictions" / f"{model}_{split}_predictions.csv")]
        for model in MODEL_ORDER
    }
    rows["ensemble"] = ensemble_rows
    return reference, rows
