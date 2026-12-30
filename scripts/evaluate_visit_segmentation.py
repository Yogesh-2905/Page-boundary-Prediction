"""Evaluate train/validation visit segmentation for all existing models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.segmentation_metrics import aggregate_metrics, document_metrics  # noqa: E402
from src.evaluation.visit_reconstruction import (  # noqa: E402
    load_prediction_map,
    load_reference_pairs,
    reconstruct_document_segments,
    reconstruct_ground_truth,
    group_pairs_by_document,
)

MODEL_PATHS = {
    "XGBoost": "xgboost",
    "Cross-Encoder": "cross_encoder",
    "OpenAI GPT-4o-mini": "openai",
}
SPLIT_SIZES = {"train": 157, "validation": 24}


def _evaluate_model(split: str, source_path: Path, prediction_path: Path) -> dict[str, object]:
    reference_pairs = load_reference_pairs(source_path)
    grouped = group_pairs_by_document(reference_pairs)
    expected_keys = {pair.key for pair in reference_pairs}
    predicted_map, coverage = load_prediction_map(prediction_path, expected_keys)
    per_document: dict[str, dict[str, object]] = {}
    incomplete_documents: dict[str, list[tuple[str, int, int]]] = {}
    for document_id, pairs in grouped.items():
        document_keys = {pair.key for pair in pairs}
        missing = sorted(document_keys - set(predicted_map))
        if missing:
            incomplete_documents[document_id] = missing
            continue
        reference_segments = reconstruct_ground_truth(document_id, pairs)
        predicted_segments = reconstruct_document_segments(document_id, pairs, predicted_map)
        per_document[document_id] = document_metrics(predicted_segments, reference_segments)
    aggregate = aggregate_metrics(per_document)
    return {
        "split": split,
        "source_rows": len(reference_pairs),
        "documents": len(grouped),
        "ground_truth_visits": sum(len(reconstruct_ground_truth(document_id, pairs)) for document_id, pairs in grouped.items()),
        "prediction_coverage": {
            "expected_pairs": coverage.expected_pairs,
            "valid_predictions": coverage.valid_predictions,
            "coverage": coverage.coverage,
            "missing_pairs": [list(key) for key in coverage.missing_pairs],
            "duplicate_pairs": [list(key) for key in coverage.duplicate_pairs],
            "unexpected_pairs": [list(key) for key in coverage.unexpected_pairs],
            "invalid_pairs": [list(key) for key in coverage.invalid_pairs],
        },
        "incomplete_documents": {document_id: [list(key) for key in keys] for document_id, keys in incomplete_documents.items()},
        "aggregate": aggregate,
        "per_document": per_document,
        "reconstructed_visits": sum(item["predicted_visits"] for item in per_document.values()),
    }


def _metric_value(metrics: dict[str, object], name: str) -> str:
    value = metrics.get(name)
    return "N/A" if value is None else f"{float(value):.6f}"


def _write_report(path: Path, results: dict[str, dict[str, dict[str, object]]]) -> None:
    lines = [
        "# Medical Visit Reconstruction and Segmentation Evaluation", "",
        "## Scope and integrity", "",
        "- Evaluation only; no model training or inference was performed.",
        "- Only train and validation prediction files were loaded.",
        "- The test split was not loaded or accessed.",
        "- Ground-truth boundaries came from the corresponding train/validation feature split rows and were used only for evaluation.",
        "- Documents were reconstructed and scored independently; documents were never concatenated.",
        "", "## Aggregate model comparison", "",
        "| Split | Model | Documents | GT visits | Reconstructed visits | Boundary F1 exact | Boundary F1 ±1 | Pk | WindowDiff | Pairwise F1 | ARI | Visit exact accuracy | Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation"):
        for model in MODEL_PATHS:
            result = results[split][model]
            metrics = result["aggregate"]
            visit = metrics["visit_exact_match"]
            lines.append(
                f"| {split} | {model} | {metrics['documents_evaluated']} | {result['ground_truth_visits']} | {result['reconstructed_visits']} | "
                f"{metrics['boundary_exact']['f1']:.6f} | {metrics['boundary_tolerance_1']['f1']:.6f} | "
                f"{_metric_value(metrics, 'pk')} | {_metric_value(metrics, 'window_diff')} | "
                f"{_metric_value(metrics, 'pairwise_f1')} | {_metric_value(metrics, 'ari')} | "
                f"{'N/A' if visit['accuracy'] is None else f'{visit['accuracy']:.6f}'} | "
                f"{result['prediction_coverage']['coverage']:.6f} |"
            )
    for split in ("train", "validation"):
        lines += ["", f"## {split.title()} details", ""]
        for model in MODEL_PATHS:
            result = results[split][model]
            lines += [
                f"### {model}", "",
                f"- Source rows: {result['source_rows']}; documents: {result['documents']}; ground-truth visits: {result['ground_truth_visits']}; reconstructed visits: {result['reconstructed_visits']}.",
                f"- Prediction coverage: {result['prediction_coverage']}.",
                f"- Incomplete documents: {result['incomplete_documents'] or 'none'}.",
                f"- Aggregate metrics: {result['aggregate']}.",
                "- Per-document metrics:",
            ]
            for document_id, metrics in result["per_document"].items():
                lines.append(f"  - {document_id}: {metrics}")
    lines += [
        "", "## Metric definitions and edge cases", "",
        "- Exact boundary F1 matches predicted and reference Page-B start positions exactly.",
        "- Boundary F1 ±1 uses one-to-one matching; each boundary can match at most one boundary.",
        "- Pk uses a document-local window floor(page_count / (2 × reference visit count)); undefined windows are reported as N/A.",
        "- WindowDiff compares the number of boundaries in each document-local window; undefined windows are reported as N/A.",
        "- Pairwise F1 compares whether every pair of pages belongs to the same reconstructed visit; documents with no page pairs are N/A.",
        "- ARI compares visit cluster assignments per page; sequences with fewer than two pages are N/A.",
        "- Visit exact-match requires identical complete start/end page ranges; no loose matching is used.",
        "- Boundary metrics are micro-aggregated; Pk, WindowDiff, pairwise F1 and ARI are macro-averaged over defined documents; visit accuracy pools exact range matches.",
        "", "## Limitations", "",
        "- The validation set contains only four documents, so validation estimates have high variance.",
        "- Training metrics are descriptive and must not be used alone to select a final model.",
        "- Prediction coverage gaps exclude affected documents from segmentation metrics and remain explicitly reported.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    results: dict[str, dict[str, dict[str, object]]] = {}
    for split in ("train", "validation"):
        source = PROJECT_ROOT / "data" / "processed" / "splits" / f"{split}_features.csv"
        results[split] = {}
        for model, prefix in MODEL_PATHS.items():
            prediction_path = PROJECT_ROOT / "artifacts" / "predictions" / f"{prefix}_{split}_predictions.csv"
            results[split][model] = _evaluate_model(split, source, prediction_path)
    output_dir = PROJECT_ROOT / "artifacts" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "visit_segmentation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_report(PROJECT_ROOT / "reports" / "visit_segmentation_report.md", results)
    print(json.dumps({split: {model: results[split][model]["aggregate"] for model in MODEL_PATHS} for split in results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
