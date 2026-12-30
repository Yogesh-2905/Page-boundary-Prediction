"""Run or connectivity-check the Stage 7 OpenAI zero-shot baseline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.openai_boundary_baseline import (  # noqa: E402
    EXPECTED_SPLIT_SIZES,
    MODEL_NAME,
    PREDICTION_COLUMNS,
    SDK_VERSION,
    _response_request,
    build_pair_examples,
    classify_error,
    create_client,
    evaluate_predictions,
    load_page_text,
    load_pair_rows,
    predict_examples,
    prediction_rows,
)


def _safe_error_message(prefix: str, error: BaseException) -> str:
    return f"{prefix}: {classify_error(error)} ({type(error).__name__})"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, results: dict[str, dict[str, object]], duration: float) -> None:
    lines = [
        "# OpenAI Zero-Shot Boundary Report", "",
        "## Configuration", "",
        "- Provider: OpenAI Responses API",
        f"- SDK: openai=={SDK_VERSION}",
        f"- Model: {MODEL_NAME}",
        "- Authentication: OPENAI_API_KEY environment variable; value is never persisted or reported.",
        "- Test split: not accessed.",
        "", "## Results", "",
        "| Split | Rows | Coverage | Accuracy | Precision | Recall | F1 | ROC-AUC | Average latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation"):
        metrics = results[split]
        fmt = lambda value: "unavailable" if value is None else f"{value:.6f}"
        roc_auc = "N/A" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.6f}"
        lines.append(
            f"| {split} | {metrics['count']} | {metrics['prediction_coverage']:.6f} | "
            f"{fmt(metrics['accuracy'])} | {fmt(metrics['precision'])} | {fmt(metrics['recall'])} | "
            f"{fmt(metrics['f1'])} | {roc_auc} | {metrics['average_latency_seconds']:.6f} |"
        )
        lines += [
            "", f"### {split} details", "",
            f"- Invalid predictions/failures: {metrics['invalid_predictions']}",
            f"- Error counts: {metrics['error_counts']}",
            f"- Confusion matrix: {metrics['confusion_matrix']}",
            f"- ROC-AUC: {roc_auc}",
            "- ROC-AUC explanation: all predictions received the same self-reported confidence, so no discriminative ranking score is available." if metrics["roc_auc"] is None else "- ROC-AUC explanation: calculated from varying self-reported confidence scores; confidence is not a calibrated probability.",
            f"- Token usage: {metrics['usage']}",
            "- Classification report:",
            str(metrics["classification_report"] or "unavailable"),
        ]
    lines += [
        "", f"- total_inference_duration_seconds: {duration:.6f}",
        "- No cost is calculated because pricing and actual usage must be verified at execution time.",
        "- Confidence is self-reported by the model and is not a calibrated probability.",
        "- No fine-tuning, prompt tuning, training examples, labels, or test data are used in prompts.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_connectivity(client: object) -> dict[str, object]:
    started = time.perf_counter()
    response = _response_request(client, "Return the requested JSON object with boundary 0, confidence 1, and reason connectivity check.")
    usage = getattr(response, "usage", None)
    return {
        "model": MODEL_NAME,
        "status": str(getattr(response, "status", "completed")),
        "latency_seconds": time.perf_counter() - started,
        "usage_available": usage is not None,
    }


def run_inference() -> int:
    try:
        client = create_client()
        check_connectivity(client)
    except Exception as exc:
        print(_safe_error_message("OpenAI connectivity check failed", exc), file=sys.stderr)
        return 2

    processed = PROJECT_ROOT / "data" / "processed"
    split_dir = processed / "splits"
    pages = load_page_text(processed / "page_text.jsonl")
    split_examples = {
        split: build_pair_examples(load_pair_rows(split_dir / f"{split}_features.csv"), pages)
        for split in ("train", "validation")
    }
    for split, examples in split_examples.items():
        if len(examples) != EXPECTED_SPLIT_SIZES[split]:
            raise ValueError(f"Unexpected {split} count: {len(examples)}")

    started = time.perf_counter()
    result_metrics: dict[str, dict[str, object]] = {}
    result_rows: dict[str, list[dict[str, object]]] = {}
    for split, examples in split_examples.items():
        predictions = predict_examples(client, examples)
        result_rows[split] = prediction_rows(examples, predictions)
        result_metrics[split] = evaluate_predictions(np.asarray([example.label for example in examples]), predictions)
    duration = time.perf_counter() - started

    for split, rows in result_rows.items():
        _write_csv(PROJECT_ROOT / "artifacts" / "predictions" / f"openai_{split}_predictions.csv", rows)
    _write_report(PROJECT_ROOT / "reports" / "openai_baseline_report.md", result_metrics, duration)
    print(f"model={MODEL_NAME}")
    print(json.dumps(result_metrics, sort_keys=True, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Run one minimal structured-output connectivity request only.")
    args = parser.parse_args()
    try:
        client = create_client()
        if args.check:
            print(json.dumps(check_connectivity(client), sort_keys=True))
            return 0
    except Exception as exc:
        print(_safe_error_message("OpenAI connectivity check failed", exc), file=sys.stderr)
        return 2
    return run_inference()


if __name__ == "__main__":
    raise SystemExit(main())
