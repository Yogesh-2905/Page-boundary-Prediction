"""Feature extraction for consecutive page pairs.

This module uses only visible page text for the five features. Ground-truth
labels are carried through as targets by the caller and are never consulted
while calculating feature values.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from math import isfinite
from typing import Any, Iterable, Mapping, Sequence

import torch


FEATURE_COLUMNS = (
    "date_change",
    "provider_change",
    "page_number_reset",
    "header_change",
    "embedding_similarity",
)
OUTPUT_COLUMNS = (
    "document_id",
    "pdf_file",
    "pair_id",
    "page_a",
    "page_b",
    *FEATURE_COLUMNS,
    "actual_boundary_label",
)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_DIMENSION = 384
HEADER_SIMILARITY_THRESHOLD = 0.75

_DATE_LABEL = re.compile(
    r"^\s*(?:visit\s+date|encounter\s+date|service\s+date|date\s+of\s+service)\s*:?[ \t]*(.*)$",
    re.IGNORECASE,
)
_DATE_VALUE = re.compile(
    r"(?:\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|"
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b)",
    re.IGNORECASE,
)
_PROVIDER_LABEL = re.compile(
    r"^\s*(?:provider|physician|attending|doctor|clinician)\s*:?[ \t]*(.*)$",
    re.IGNORECASE,
)
_PRINTED_PAGE = re.compile(r"\bpage\s*[:#]?\s*(\d+)(?:\s+of\s+\d+)?\b", re.IGNORECASE)
_DIVISION = re.compile(r"\bdivision\s+of\s+([^,|\n]+)", re.IGNORECASE)
_CONTINUATION_DEPARTMENT = re.compile(r"\|\s*([^|\n]+?)\s*\|\s*encounter\b", re.IGNORECASE)


@dataclass(frozen=True)
class PageText:
    document_id: str
    pdf_file: str
    page_number: int
    page_text: str


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _next_value(lines: Sequence[str], index: int, inline: str) -> str | None:
    if inline.strip():
        return inline.strip()
    for candidate in lines[index + 1 : index + 3]:
        if candidate.strip():
            return candidate.strip()
    return None


def _parse_date(value: str) -> str | None:
    match = _DATE_VALUE.search(value)
    if not match:
        return None
    raw = match.group(0).replace("  ", " ").strip()
    formats = ("%m/%d/%Y", "%m-%d-%Y", "%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y")
    for date_format in formats:
        try:
            return datetime.strptime(raw, date_format).date().isoformat()
        except ValueError:
            continue
    return None


def extract_encounter_date(text: str) -> str | None:
    """Return a normalized labeled encounter/service date, if unambiguous."""

    lines = _nonempty_lines(text)
    values = []
    for index, line in enumerate(lines):
        match = _DATE_LABEL.match(line)
        if match:
            parsed = _parse_date(_next_value(lines, index, match.group(1)) or "")
            if parsed:
                values.append(parsed)
    unique = set(values)
    return next(iter(unique)) if len(unique) == 1 else None


def extract_provider(text: str) -> str | None:
    """Return a normalized provider value from an explicit provider label."""

    lines = _nonempty_lines(text)
    values = []
    for index, line in enumerate(lines):
        match = _PROVIDER_LABEL.match(line)
        if match:
            value = _next_value(lines, index, match.group(1))
            if value:
                normalized = _normalize(value).replace("dr. ", "").replace(" dr ", " ")
                if normalized:
                    values.append(normalized)
    unique = set(values)
    return next(iter(unique)) if len(unique) == 1 else None


def extract_printed_page_number(text: str) -> int | None:
    """Return the first explicit printed page number, not the physical index."""

    match = _PRINTED_PAGE.search(text)
    return int(match.group(1)) if match else None


def extract_header(text: str) -> str | None:
    """Extract a normalized department/title-like header from visible text."""

    lines = _nonempty_lines(text)[:12]
    prefix = "\n".join(lines)
    division = _DIVISION.search(prefix)
    if division:
        return _normalize(f"division {division.group(1)}")
    continuation = _CONTINUATION_DEPARTMENT.search(prefix)
    if continuation:
        return _normalize(f"department {continuation.group(1)}")
    for line in lines:
        if _normalize(line) in {"encounter note", "progress note", "consultation note"}:
            return _normalize(line)
    if lines:
        return _normalize(" ".join(lines[:3]).replace("(continued)", "")) or None
    return None


def date_change(text_a: str, text_b: str) -> int:
    date_a, date_b = extract_encounter_date(text_a), extract_encounter_date(text_b)
    return int(date_a is not None and date_b is not None and date_a != date_b)


def provider_change(text_a: str, text_b: str) -> int:
    provider_a, provider_b = extract_provider(text_a), extract_provider(text_b)
    return int(provider_a is not None and provider_b is not None and provider_a != provider_b)


def page_number_reset(text_a: str, text_b: str) -> int:
    page_a, page_b = extract_printed_page_number(text_a), extract_printed_page_number(text_b)
    return int(page_a is not None and page_b == 1 and page_a != 1)


def header_change(text_a: str, text_b: str) -> int:
    header_a, header_b = extract_header(text_a), extract_header(text_b)
    if not header_a or not header_b:
        return 0
    if header_a.startswith(("division ", "department ")) and header_b.startswith(
        ("division ", "department ")
    ):
        return int(header_a != header_b)
    similarity = SequenceMatcher(None, header_a, header_b).ratio()
    return int(similarity < HEADER_SIMILARITY_THRESHOLD)


def cosine_similarity(embedding_a: Any, embedding_b: Any) -> float:
    """Return a finite cosine similarity clamped to the mathematical range."""

    vector_a = torch.as_tensor(embedding_a, dtype=torch.float32).reshape(1, -1)
    vector_b = torch.as_tensor(embedding_b, dtype=torch.float32).reshape(1, -1)
    value = float(torch.nn.functional.cosine_similarity(vector_a, vector_b).item())
    if not isfinite(value):
        raise ValueError("Cosine similarity is not finite")
    return max(-1.0, min(1.0, value))


def load_offline_embedding_model(model_name: str = MODEL_NAME):
    """Load the approved cached model without permitting downloads."""

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_name,
        device="cpu",
        model_kwargs={"local_files_only": True},
    )
    dimension = model.get_embedding_dimension()
    if dimension != MODEL_DIMENSION:
        raise ValueError(f"Expected {MODEL_DIMENSION}-dimensional embeddings, got {dimension}")
    return model


def generate_feature_rows(
    pair_rows: Iterable[Mapping[str, str]],
    pages: Mapping[tuple[str, int], PageText],
    model: Any,
) -> list[dict[str, Any]]:
    """Generate rows while preserving the supplied document/pair order."""

    pairs = list(pair_rows)
    page_keys: list[tuple[str, int]] = []
    for row in pairs:
        page_keys.extend(
            [
                (row["document_id"], int(row["page_a"])),
                (row["document_id"], int(row["page_b"])),
            ]
        )
    unique_keys = list(dict.fromkeys(page_keys))
    texts = [pages[key].page_text for key in unique_keys]
    embeddings = model.encode(texts, convert_to_tensor=True, normalize_embeddings=False, show_progress_bar=False)
    embedding_by_key = {key: embeddings[index] for index, key in enumerate(unique_keys)}

    output: list[dict[str, Any]] = []
    for row in pairs:
        page_a = pages[(row["document_id"], int(row["page_a"]))]
        page_b = pages[(row["document_id"], int(row["page_b"]))]
        values = {
            "date_change": date_change(page_a.page_text, page_b.page_text),
            "provider_change": provider_change(page_a.page_text, page_b.page_text),
            "page_number_reset": page_number_reset(page_a.page_text, page_b.page_text),
            "header_change": header_change(page_a.page_text, page_b.page_text),
            "embedding_similarity": cosine_similarity(
                embedding_by_key[(row["document_id"], int(row["page_a"]))],
                embedding_by_key[(row["document_id"], int(row["page_b"]))],
            ),
        }
        output.append(
            {
                "document_id": row["document_id"],
                "pdf_file": row["pdf_file"],
                "pair_id": row["pair_id"],
                "page_a": int(row["page_a"]),
                "page_b": int(row["page_b"]),
                **values,
                "actual_boundary_label": int(row["actual_boundary_label"]),
            }
        )
    return output
