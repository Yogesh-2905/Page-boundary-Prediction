"""Generate Stage 4B page-pair features using the approved offline model."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering.page_pair_features import (  # noqa: E402
    FEATURE_COLUMNS,
    MODEL_DIMENSION,
    MODEL_NAME,
    PageText,
    extract_encounter_date,
    extract_header,
    extract_provider,
    generate_feature_rows,
    load_offline_embedding_model,
)


def _read_pages(path: Path) -> dict[tuple[str, int], PageText]:
    pages: dict[tuple[str, int], PageText] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        page = PageText(row["document_id"], row["pdf_file"], int(row["page_number"]), row["page_text"])
        pages[(page.document_id, page.page_number)] = page
    return pages


def _read_pairs(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "document_id", "pdf_file", "pair_id", "page_a", "page_b", *FEATURE_COLUMNS, "actual_boundary_label"
        ))
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows: list[dict[str, object]]) -> dict[str, object]:
    missing = {feature: 0 for feature in FEATURE_COLUMNS}
    distributions: dict[str, dict[str, float]] = {}
    for feature in FEATURE_COLUMNS:
        values = [row[feature] for row in rows if row[feature] is not None]
        missing[feature] = len(rows) - len(values)
        numeric = [float(value) for value in values]
        distributions[feature] = {
            "min": min(numeric),
            "max": max(numeric),
            "mean": sum(numeric) / len(numeric),
        }
    return {"missing": missing, "distributions": distributions}


def _write_report(report_path: Path, all_rows: list[dict[str, object]], split_rows: dict[str, list[dict[str, object]]], pages: dict[tuple[str, int], PageText], test_summary: str) -> None:
    summary = _summary(all_rows)
    date_coverage = sum(extract_encounter_date(page.page_text) is not None for page in pages.values())
    provider_coverage = sum(extract_provider(page.page_text) is not None for page in pages.values())
    header_coverage = sum(extract_header(page.page_text) is not None for page in pages.values())
    binary_ok = all(row[feature] in (0, 1) for row in all_rows for feature in FEATURE_COLUMNS[:4])
    similarity_ok = all(-1.0 <= float(row["embedding_similarity"]) <= 1.0 and math.isfinite(float(row["embedding_similarity"])) for row in all_rows)
    label_counts = Counter(int(row["actual_boundary_label"]) for row in all_rows)
    checks_pass = binary_ok and similarity_ok and len(all_rows) == 211 and label_counts == Counter({0: 119, 1: 92})
    status = "PASS" if checks_pass else "FAIL"
    lines = [
        "# Feature Engineering Report", "", "## Generated features", "",
        "| Feature | Definition |", "|---|---|",
        "| `date_change` | 1 only when two explicit labeled encounter/service dates are found and differ. |",
        "| `provider_change` | 1 only when two explicit provider-context values are found and differ. |",
        "| `page_number_reset` | 1 when printed Page B number is 1 and Page A is a different printed number. |",
        "| `header_change` | 1 when normalized department/title-like headers have SequenceMatcher similarity below 0.75. |",
        "| `embedding_similarity` | Cosine similarity from offline `sentence-transformers/all-MiniLM-L6-v2` embeddings. |",
        "", "## Model", "", f"- Model: `{MODEL_NAME}`", f"- Embedding dimensions: {MODEL_DIMENSION}", "- Device: CPU", "- Loading: local-files-only/offline mode", "",
        "## Records per split", "", "| Split | Rows | Positive | Negative |", "|---|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        counts = Counter(int(row["actual_boundary_label"]) for row in split_rows[split])
        lines.append(f"| {split} | {len(split_rows[split])} | {counts[1]} | {counts[0]} |")
    lines += ["", "## Coverage and missing values", "", f"- Date extraction coverage: {date_coverage}/{len(pages)} pages", f"- Provider extraction coverage: {provider_coverage}/{len(pages)} pages", f"- Header extraction coverage: {header_coverage}/{len(pages)} pages", ""]
    lines += ["| Feature | Missing values | Min | Max | Mean |", "|---|---:|---:|---:|---:|"]
    for feature in FEATURE_COLUMNS:
        stats = summary["distributions"][feature]
        lines.append(f"| `{feature}` | {summary['missing'][feature]} | {stats['min']:.6f} | {stats['max']:.6f} | {stats['mean']:.6f} |")
    lines += ["", "## Leakage verification", "", "- Feature values use only visible page text and the approved local embedding model.", "- `actual_boundary_label` is retained only as the target and is not used in feature calculations.", "- No JSON visit metadata, encounter IDs, patient demographics, or split reassignment was used.", "", "## Ambiguities and limitations", "", "- Labeled date/provider fields absent from continuation pages produce conservative zeros.", "- Header extraction is heuristic and uses department/title-like text; it is not a clinical header truth label.", "- Page-number reset detects only explicit printed numbering patterns.", "- Feature generation does not establish predictive accuracy.", "", "## Tests", "", f"- {test_summary}", "", "## Final recommendation", "", f"**{status}**"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    processed = PROJECT_ROOT / "data" / "processed"
    pages = _read_pages(processed / "page_text.jsonl")
    split_paths = {name: PROJECT_ROOT / "data" / "splits" / f"{name}.csv" for name in ("train", "validation", "test")}
    split_input = {name: _read_pairs(path) for name, path in split_paths.items()}
    model = load_offline_embedding_model()
    split_rows = {name: generate_feature_rows(rows, pages, model) for name, rows in split_input.items()}
    all_rows = split_rows["train"] + split_rows["validation"] + split_rows["test"]
    outputs = {
        "master": processed / "page_pair_features.csv",
        "train": processed / "splits" / "train_features.csv",
        "validation": processed / "splits" / "validation_features.csv",
        "test": processed / "splits" / "test_features.csv",
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("Refusing to overwrite existing feature dataset")
    _write_csv(outputs["master"], all_rows)
    for name in ("train", "validation", "test"):
        _write_csv(outputs[name], split_rows[name])
    _write_report(PROJECT_ROOT / "reports" / "feature_engineering_report.md", all_rows, split_rows, pages, "Pending focused tests")
    print(f"Generated {len(all_rows)} master rows")
    print(f"Embedding model: {MODEL_NAME}, dimension={model.get_embedding_dimension()}, device={model.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
