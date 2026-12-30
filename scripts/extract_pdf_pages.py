"""Run Stage 4A page-level PDF text extraction from the project root."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_extraction.pdf_text_extractor import (  # noqa: E402
    DEFAULT_MIN_TEXT_CHARACTERS,
    extract_documents,
    load_document_mappings,
    write_jsonl,
)


def _write_report(
    report_path: Path,
    pdf_count: int,
    result,
    warnings: list[str],
) -> None:
    successful = sum(record["extraction_status"] == "success" for record in result.records)
    review = sum(
        record["extraction_status"] == "requires_ocr_review" for record in result.records
    )
    failed_pages = sum(
        record["extraction_status"] == "extraction_failed" for record in result.records
    )
    status = "FAIL" if result.failures else ("WARNING" if review else "PASS")
    lines = [
        "# PDF Extraction Report",
        "",
        "## Summary",
        "",
        f"- PDFs processed: {pdf_count}",
        f"- Total pages processed: {len(result.records)}",
        f"- Successful text-extraction pages: {successful}",
        f"- Empty or insufficient-text pages requiring OCR review: {review}",
        f"- Page extraction failures: {failed_pages}",
        "",
        "## Per-document page counts",
        "",
        "| Document ID | Extracted page count |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {document_id} | {count} |"
        for document_id, count in result.document_page_counts.items()
    )
    lines.extend(["", "## Extraction failures", ""])
    lines.extend(f"- {failure}" for failure in result.failures) if result.failures else lines.append("- None.")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("- None.")
    lines.extend(
        [
            "",
            "## Scope and data protection",
            "",
            "- Extraction used only the original PDFs and the document identity manifest.",
            "- No OCR, visit labels, feature engineering, modeling, or external API was used.",
            "- Original PDFs, JSON, ground-truth CSV, and split CSVs were not modified.",
            "",
            "## Final recommendation",
            "",
            f"**{status}**",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-text-characters", type=int, default=DEFAULT_MIN_TEXT_CHARACTERS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pdf_dir = PROJECT_ROOT / "data" / "raw_pdfs"
    mapping_csv = PROJECT_ROOT / "data" / "ground_truth" / "ground_truth.csv"
    output_path = PROJECT_ROOT / "data" / "processed" / "page_text.jsonl"
    report_path = PROJECT_ROOT / "reports" / "pdf_extraction_report.md"

    mappings = load_document_mappings(mapping_csv)
    actual_pdfs = {path.name for path in pdf_dir.glob("*.pdf")}
    mapped_pdfs = {mapping.pdf_file for mapping in mappings}
    warnings: list[str] = []
    missing = sorted(mapped_pdfs - actual_pdfs)
    extra = sorted(actual_pdfs - mapped_pdfs)
    if missing:
        warnings.append(f"Missing mapped PDFs: {', '.join(missing)}")
    if extra:
        warnings.append(f"Unmapped PDFs: {', '.join(extra)}")

    result = extract_documents(pdf_dir, mappings, args.min_text_characters)
    write_jsonl(result.records, output_path)
    _write_report(report_path, len(mappings), result, warnings)
    logging.info("Wrote %d page records to %s", len(result.records), output_path)
    logging.info("Wrote extraction report to %s", report_path)
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
