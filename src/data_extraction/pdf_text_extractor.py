"""Deterministic page-level text extraction for the Capstone 3 PDFs."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:  # PyMuPDF exposes the modern import name as ``pymupdf``.
    import pymupdf
except ImportError:  # pragma: no cover - compatibility with older installations.
    import fitz as pymupdf


LOGGER = logging.getLogger(__name__)
DEFAULT_MIN_TEXT_CHARACTERS = 20
REQUIRED_MAPPING_COLUMNS = ("document_id", "pdf_file")


@dataclass(frozen=True)
class DocumentMapping:
    """The non-sensitive document identity needed to name extracted pages."""

    document_id: str
    pdf_file: str


@dataclass(frozen=True)
class ExtractionResult:
    """Extraction output and document-level failures."""

    records: list[dict[str, Any]]
    document_page_counts: dict[str, int]
    failures: list[str]


def load_document_mappings(mapping_csv: Path) -> list[DocumentMapping]:
    """Load document IDs and PDF names in the CSV's existing row/document order.

    The CSV is used only as an identity manifest. Ground-truth label columns are
    not read or used for extraction.
    """

    mappings: list[DocumentMapping] = []
    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    with mapping_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or any(
            column not in reader.fieldnames for column in REQUIRED_MAPPING_COLUMNS
        ):
            raise ValueError(
                f"{mapping_csv} must contain columns: {', '.join(REQUIRED_MAPPING_COLUMNS)}"
            )
        for row in reader:
            document_id = (row.get("document_id") or "").strip()
            pdf_file = (row.get("pdf_file") or "").strip()
            if not document_id or not pdf_file:
                raise ValueError("document_id and pdf_file must be non-empty")
            if document_id in seen_ids or pdf_file in seen_files:
                continue
            seen_ids.add(document_id)
            seen_files.add(pdf_file)
            mappings.append(DocumentMapping(document_id, pdf_file))
    return mappings


def _page_record(
    mapping: DocumentMapping,
    page_number: int,
    page_text: str,
    min_text_characters: int,
    status: str | None = None,
) -> dict[str, Any]:
    """Build one stable JSONL record and derive its count from stored text."""

    character_count = len(page_text)
    if status is None:
        status = (
            "success"
            if len(page_text.strip()) >= min_text_characters
            else "requires_ocr_review"
        )
    return {
        "document_id": mapping.document_id,
        "pdf_file": mapping.pdf_file,
        "page_number": page_number,
        "page_text": page_text,
        "character_count": character_count,
        "extraction_status": status,
    }


def extract_documents(
    pdf_dir: Path,
    mappings: list[DocumentMapping],
    min_text_characters: int = DEFAULT_MIN_TEXT_CHARACTERS,
) -> ExtractionResult:
    """Extract every page from each mapped PDF without OCR or label access."""

    if min_text_characters < 1:
        raise ValueError("min_text_characters must be at least 1")

    records: list[dict[str, Any]] = []
    page_counts: dict[str, int] = {}
    failures: list[str] = []
    for mapping in mappings:
        pdf_path = pdf_dir / mapping.pdf_file
        try:
            with pymupdf.open(pdf_path) as document:
                page_counts[mapping.document_id] = document.page_count
                for index in range(document.page_count):
                    page_number = index + 1
                    try:
                        page_text = document.load_page(index).get_text("text")
                        records.append(
                            _page_record(
                                mapping,
                                page_number,
                                page_text,
                                min_text_characters,
                            )
                        )
                    except Exception as error:  # noqa: BLE001 - preserve page failure.
                        LOGGER.exception(
                            "Failed to extract %s page %d", mapping.pdf_file, page_number
                        )
                        records.append(
                            _page_record(
                                mapping,
                                page_number,
                                "",
                                min_text_characters,
                                status="extraction_failed",
                            )
                        )
                        failures.append(
                            f"{mapping.pdf_file} page {page_number}: {type(error).__name__}: {error}"
                        )
        except Exception as error:  # noqa: BLE001 - report document failures.
            LOGGER.exception("Failed to open %s", pdf_path)
            failures.append(f"{mapping.pdf_file}: {type(error).__name__}: {error}")
    return ExtractionResult(records, page_counts, failures)


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write records in deterministic order with one JSON object per line."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
