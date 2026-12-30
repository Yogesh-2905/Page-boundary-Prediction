"""Focused tests for Stage 4A page-level extraction behavior."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.data_extraction.pdf_text_extractor import (
    DocumentMapping,
    _page_record,
    extract_documents,
    load_document_mappings,
)


class PdfTextExtractionTests(unittest.TestCase):
    def test_page_numbering_document_association_order_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_path = root / "sample.pdf"
            mapping_path = root / "mapping.csv"
            document = pymupdf.open()
            for text in ("first page", "second page"):
                page = document.new_page()
                page.insert_text((72, 72), text)
            document.save(pdf_path)
            document.close()
            with mapping_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("document_id", "pdf_file"))
                writer.writeheader()
                writer.writerow({"document_id": "document_001", "pdf_file": "sample.pdf"})

            mappings = load_document_mappings(mapping_path)
            result = extract_documents(root, mappings)

        self.assertEqual(result.failures, [])
        self.assertEqual(result.document_page_counts, {"document_001": 2})
        self.assertEqual([record["page_number"] for record in result.records], [1, 2])
        self.assertEqual([record["document_id"] for record in result.records], ["document_001"] * 2)
        self.assertEqual([record["pdf_file"] for record in result.records], ["sample.pdf"] * 2)
        self.assertEqual(
            [record["page_text"].strip() for record in result.records],
            ["first page", "second page"],
        )

    def test_empty_page_requires_ocr_review(self) -> None:
        record = _page_record(DocumentMapping("document_001", "empty.pdf"), 1, "", 20)
        self.assertEqual(record["character_count"], 0)
        self.assertEqual(record["extraction_status"], "requires_ocr_review")

    def test_character_count_matches_stored_text(self) -> None:
        text = "line one\nline two"
        record = _page_record(DocumentMapping("document_001", "sample.pdf"), 1, text, 20)
        self.assertEqual(record["character_count"], len(text))


if __name__ == "__main__":
    unittest.main()
