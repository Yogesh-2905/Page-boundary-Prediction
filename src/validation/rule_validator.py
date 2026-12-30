"""Explainable, ground-truth-independent checks for reconstructed visits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from src.evaluation.visit_reconstruction import VisitSegment
from src.feature_engineering.page_pair_features import (
    extract_encounter_date,
    extract_header,
    extract_provider,
)


@dataclass(frozen=True)
class ValidationFinding:
    rule: str
    severity: str
    explanation: str
    evidence: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "rule": self.rule,
            "severity": self.severity,
            "explanation": self.explanation,
            "evidence": list(self.evidence),
        }


def _page_range(segment: VisitSegment) -> list[int]:
    return list(range(segment.start_page, segment.end_page + 1))


def validate_visit(
    segment: VisitSegment,
    pages: Mapping[tuple[str, int], str],
    *,
    min_visit_characters: int = 40,
    unusual_visit_page_count: int = 20,
) -> list[ValidationFinding]:
    """Return review signals for one segment using visible page text only."""

    findings: list[ValidationFinding] = []
    page_numbers = _page_range(segment)
    texts = [pages.get((segment.document_id, page)) for page in page_numbers]
    missing = [str(page) for page, text in zip(page_numbers, texts, strict=True) if text is None]
    if missing:
        findings.append(ValidationFinding(
            "missing_page_text", "high",
            "One or more pages in the reconstructed visit have no extracted text.",
            tuple(f"page={page}" for page in missing),
        ))
    nonempty = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
    if not nonempty:
        findings.append(ValidationFinding(
            "empty_visit_text", "high",
            "The reconstructed visit has no usable visible page text.",
            (f"page_range={segment.start_page}-{segment.end_page}",),
        ))
    elif sum(len(text) for text in nonempty) < min_visit_characters:
        findings.append(ValidationFinding(
            "short_visit", "medium",
            "The reconstructed visit contains unusually little visible text.",
            (f"characters={sum(len(text) for text in nonempty)}", f"threshold={min_visit_characters}"),
        ))
    gaps = [str(left) for left, right in zip(page_numbers, page_numbers[1:]) if right != left + 1]
    if gaps:
        findings.append(ValidationFinding(
            "page_sequence_gap", "high",
            "The reconstructed visit contains a non-consecutive physical page sequence.",
            tuple(f"gap_after_page={page}" for page in gaps),
        ))
    if segment.page_count > unusual_visit_page_count:
        findings.append(ValidationFinding(
            "unusual_visit_length", "medium",
            "The reconstructed visit is unusually long and should be reviewed for an unintended merge.",
            (f"page_count={segment.page_count}", f"threshold={unusual_visit_page_count}"),
        ))

    dates = {extract_encounter_date(text) for text in nonempty}
    dates.discard(None)
    providers = {extract_provider(text) for text in nonempty}
    providers.discard(None)
    if len(dates) > 1:
        findings.append(ValidationFinding(
            "inconsistent_visit_dates", "medium",
            "Multiple explicit encounter dates occur within one reconstructed visit; this is a review signal, not proof of an error.",
            tuple(sorted(f"date={date}" for date in dates)),
        ))
    if len(providers) > 1:
        findings.append(ValidationFinding(
            "provider_change_within_visit", "medium",
            "Multiple explicit providers occur within one reconstructed visit; provider changes can be legitimate.",
            tuple(sorted(f"provider={provider}" for provider in providers)),
        ))
    headers = [extract_header(text) for text in nonempty]
    if headers and all(header is None for header in headers):
        findings.append(ValidationFinding(
            "missing_visit_structure", "low",
            "No recognizable visible header structure was found for this visit.",
            (f"pages_checked={len(nonempty)}",),
        ))
    return findings


def validate_boundaries(
    document_id: str,
    segments: Sequence[VisitSegment],
    pages: Mapping[tuple[str, int], str],
) -> list[ValidationFinding]:
    """Flag boundaries with weak visible structural evidence for review."""

    findings: list[ValidationFinding] = []
    for left, right in zip(segments, segments[1:]):
        left_text = pages.get((document_id, left.end_page), "")
        right_text = pages.get((document_id, right.start_page), "")
        signals = []
        left_date, right_date = extract_encounter_date(left_text), extract_encounter_date(right_text)
        if left_date and right_date and left_date != right_date:
            signals.append(f"date_change={left_date}->{right_date}")
        left_provider, right_provider = extract_provider(left_text), extract_provider(right_text)
        if left_provider and right_provider and left_provider != right_provider:
            signals.append(f"provider_change={left_provider}->{right_provider}")
        left_header, right_header = extract_header(left_text), extract_header(right_text)
        if left_header and right_header and left_header != right_header:
            signals.append("header_change=true")
        if not signals:
            findings.append(ValidationFinding(
                "suspicious_boundary", "medium",
                "A reconstructed visit boundary has no explicit visible date, provider, or header transition signal; human review may be useful.",
                (f"boundary_before_page={right.start_page}",),
            ))
    return findings
