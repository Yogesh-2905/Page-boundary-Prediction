"""Run Stage 9 test inference and final multi-model comparison."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.stage9_evaluation import (  # noqa: E402
    ENSEMBLE_COLUMNS,
    MODEL_LABELS,
    MODEL_ORDER,
    build_ensemble_rows,
    evaluate_prediction_file,
    read_rows,
    validate_prediction_file,
    write_rows,
)
from src.models.cross_encoder_boundary import (  # noqa: E402
    build_pair_examples as build_cross_examples,
    load_offline_cross_encoder,
    load_pair_rows as load_cross_rows,
    load_page_text as load_cross_page_text,
    prediction_rows as cross_prediction_rows,
    predict_probabilities,
)
from src.models.openai_boundary_baseline import (  # noqa: E402
    MODEL_NAME as OPENAI_MODEL_NAME,
    _response_request,
    create_client,
    classify_error,
    parse_response,
    predict_examples,
)
from src.models.xgboost_baseline import (  # noqa: E402
    load_feature_dataset,
    predict_dataset,
    prediction_rows as xgboost_prediction_rows,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def _minimal_openai_check(client: object) -> dict[str, object]:
    started = time.perf_counter()
    response = _response_request(client, "Return boundary 0, confidence 1, and reason connectivity check.")
    parse_response(response)
    usage = getattr(response, "usage", None)
    return {
        "model": OPENAI_MODEL_NAME,
        "status": str(getattr(response, "status", "completed")),
        "latency_seconds": time.perf_counter() - started,
        "usage": {
            "input_tokens": getattr(usage, "input_tokens", None) if usage is not None else None,
            "output_tokens": getattr(usage, "output_tokens", None) if usage is not None else None,
            "total_tokens": getattr(usage, "total_tokens", None) if usage is not None else None,
        },
    }


def _test_reference_rows() -> list[dict[str, str]]:
    return read_rows(PROJECT_ROOT / "data" / "processed" / "splits" / "test_features.csv")


def _generate_xgboost(test_path: Path, output_path: Path) -> dict[str, object]:
    dataset = load_feature_dataset(test_path)
    model = __import__("xgboost").XGBClassifier()
    model.load_model(str(PROJECT_ROOT / "artifacts" / "models" / "xgboost_baseline.json"))
    started = time.perf_counter()
    labels, probabilities = predict_dataset(model, dataset)
    duration = time.perf_counter() - started
    rows = xgboost_prediction_rows(dataset, labels, probabilities)
    write_rows(output_path, rows)
    return {"duration_seconds": duration, "average_latency_seconds": duration / len(rows), "rows": len(rows)}


def _generate_cross_encoder(test_path: Path, output_path: Path) -> dict[str, object]:
    pages = load_cross_page_text(PROJECT_ROOT / "data" / "processed" / "page_text.jsonl")
    examples = build_cross_examples(load_cross_rows(test_path), pages)
    model = load_offline_cross_encoder(model_path=PROJECT_ROOT / "artifacts" / "models" / "cross_encoder_boundary")
    started = time.perf_counter()
    probabilities = predict_probabilities(model, examples)
    duration = time.perf_counter() - started
    rows = cross_prediction_rows(examples, probabilities)
    write_rows(output_path, rows)
    return {"duration_seconds": duration, "average_latency_seconds": duration / len(rows), "rows": len(rows)}


def _generate_openai(test_path: Path, output_path: Path, client: object) -> dict[str, object]:
    pages = load_cross_page_text(PROJECT_ROOT / "data" / "processed" / "page_text.jsonl")
    rows = load_cross_rows(test_path)
    examples = build_cross_examples(rows, pages)
    predictions = predict_examples(client, examples)
    output_rows = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    usage_available = True
    for example, prediction in zip(examples, predictions, strict=True):
        for key in usage:
            value = prediction.usage.get(key)
            if value is None:
                usage_available = False
            else:
                usage[key] += value
        output_rows.append({
            "document_id": example.document_id,
            "pdf_file": example.pdf_file,
            "pair_id": example.pair_id,
            "page_a": example.page_a,
            "page_b": example.page_b,
            "actual_boundary_label": example.label,
            "predicted_boundary_label": prediction.boundary if prediction.response_valid else "",
            "confidence": prediction.confidence if prediction.response_valid else "",
            "reason": prediction.reason,
            "inference_latency_seconds": prediction.latency_seconds,
            "response_valid": prediction.response_valid,
            "error_category": prediction.error_category or "",
        })
    write_rows(output_path, output_rows)
    return {
        "duration_seconds": sum(float(row["inference_latency_seconds"]) for row in output_rows),
        "average_latency_seconds": sum(float(row["inference_latency_seconds"]) for row in output_rows) / len(output_rows),
        "rows": len(output_rows),
        "usage": usage if usage_available else None,
        "usage_available": usage_available,
        "model": OPENAI_MODEL_NAME,
    }


def _model_prediction_paths(split: str) -> dict[str, Path]:
    return {
        model: PROJECT_ROOT / "artifacts" / "predictions" / f"{model}_{split}_predictions.csv"
        for model in MODEL_ORDER
    }


def _write_ensemble_outputs(split: str, reference_rows: list[dict[str, str]]) -> dict[str, object]:
    model_rows = {model: read_rows(path) for model, path in _model_prediction_paths(split).items()}
    ensemble_rows, agreement = build_ensemble_rows(reference_rows, model_rows)
    path = PROJECT_ROOT / "artifacts" / "predictions" / f"ensemble_{split}_predictions.csv"
    write_rows(path, ensemble_rows, ENSEMBLE_COLUMNS)
    return {"path": str(path), "agreement": agreement}


def _ensure_test_predictions(
    test_path: Path,
    test_rows: list[dict[str, str]],
    prediction_paths: dict[str, Path] | None = None,
) -> tuple[dict[str, object], object | None, dict[str, object] | None]:
    prediction_paths = prediction_paths or {
        "xgboost": PROJECT_ROOT / "artifacts" / "predictions" / "xgboost_test_predictions.csv",
        "cross_encoder": PROJECT_ROOT / "artifacts" / "predictions" / "cross_encoder_test_predictions.csv",
        "openai": PROJECT_ROOT / "artifacts" / "predictions" / "openai_test_predictions.csv",
    }
    validation: dict[str, object] = {}
    inference: dict[str, object] = {}
    for model in ("xgboost", "cross_encoder"):
        result = validate_prediction_file(prediction_paths[model], test_rows)
        validation[model] = result
        if not result["valid"]:
            raise RuntimeError(f"Existing {model} test predictions are invalid: {result}")
        inference[model] = {"reused": True, "rows": result["rows"]}

    openai_validation = validate_prediction_file(prediction_paths["openai"], test_rows)
    validation["openai"] = openai_validation
    if openai_validation["valid"]:
        inference["openai"] = {"reused": True, "rows": openai_validation["rows"]}
        return validation, None, inference
    if openai_validation["exists"]:
        raise RuntimeError(f"Existing openai test predictions are invalid: {openai_validation}")

    client = create_client()
    connectivity = _minimal_openai_check(client)
    openai_inference = _generate_openai(test_path, prediction_paths["openai"], client)
    openai_inference["reused"] = False
    validation["openai_after_generation"] = validate_prediction_file(prediction_paths["openai"], test_rows)
    if not validation["openai_after_generation"]["valid"]:
        raise RuntimeError(f"Generated openai test predictions are invalid: {validation['openai_after_generation']}")
    inference["openai"] = openai_inference
    return validation, connectivity, inference


def _report(results: dict[str, object]) -> str:
    lines = [
        "# Stage 9 Final Test Evaluation and Multi-Model Comparison", "",
        "## Scope", "",
        "- Test inference was run only for the fixed test split after the required artifact and OpenAI readiness checks.",
        "- No model was retrained or threshold-tuned.",
        "- Ground-truth labels were used only after inference for evaluation.",
        "- The four test documents are the fixed document-level test split.",
        "", "## Aggregate comparison", "",
        "| Split | Model | Documents | GT visits | Reconstructed visits | Boundary precision | Boundary recall | Boundary F1 | Boundary F1 +/-1 | Pk | WindowDiff | Pairwise F1 | ARI | Visit exact accuracy | Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        for model in (*MODEL_ORDER, "ensemble"):
            item = results[split][model]
            aggregate = item["aggregate"]
            visit = aggregate["visit_exact_match"]
            def fmt(value: object) -> str:
                return "N/A" if value is None else f"{float(value):.6f}"
            lines.append(
                f"| {split} | {MODEL_LABELS.get(model, 'Majority ensemble')} | {item['documents']} | {item['ground_truth_visits']} | {item['reconstructed_visits']} | "
                f"{fmt(aggregate['boundary_precision'])} | {fmt(aggregate['boundary_recall'])} | {fmt(aggregate['boundary_exact']['f1'])} | "
                f"{fmt(aggregate['boundary_tolerance_1']['f1'])} | {fmt(aggregate['pk'])} | {fmt(aggregate['window_diff'])} | "
                f"{fmt(aggregate['pairwise_f1'])} | {fmt(aggregate['ari'])} | {fmt(visit['accuracy'])} | {item['prediction_coverage']['coverage']:.6f} |"
            )
    lines += ["", "## Test model agreement", ""]
    for model in MODEL_ORDER:
        agreement = results["test"][model].get("agreement")
        if agreement:
            lines.append(f"- {MODEL_LABELS[model]}: {agreement}")
    lines += [
        "", "## API usage and latency", "",
        f"- OpenAI test usage: {results['test']['openai'].get('inference')}.",
        "- Estimated cost: N/A; no fixed pricing assumption is embedded in the experiment report.",
        f"- XGBoost test inference timing: {results['test']['xgboost'].get('inference')}.",
        f"- Cross-Encoder test inference timing: {results['test']['cross_encoder'].get('inference')}.",
        "", "## Metric methodology", "",
        "- Stage 8 reconstruction and metric implementations were reused.",
        "- Boundary metrics use micro counts; Pk, WindowDiff, pairwise F1 and ARI are macro averages over defined documents; visit accuracy pools exact range matches.",
        "- Tolerance matching is one-to-one. Pk and WindowDiff use document-local windows; undefined edge cases are reported as N/A.",
        "", "## Observations", "",
        "- Test results are independent evaluation only and must not be used for further tuning.",
        "- Validation contains four documents, so validation-to-test comparisons have high uncertainty.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run authorized test inference and evaluation.")
    args = parser.parse_args()
    if not args.run:
        parser.error("Use --run to execute the authorized Stage 9 evaluation.")

    try:
        test_path = PROJECT_ROOT / "data" / "processed" / "splits" / "test_features.csv"
        test_rows = _test_reference_rows()
        validation, connectivity, inference = _ensure_test_predictions(test_path, test_rows)
    except Exception as exc:
        print(f"Stage 9 preparation failed: {classify_error(exc)} ({type(exc).__name__})", file=sys.stderr)
        return 2

    results: dict[str, object] = {"connectivity": connectivity, "inference": inference, "prediction_validation": validation, "splits": {}}
    for split, reference in (("train", read_rows(PROJECT_ROOT / "data" / "processed" / "splits" / "train_features.csv")), ("validation", read_rows(PROJECT_ROOT / "data" / "processed" / "splits" / "validation_features.csv")), ("test", test_rows)):
        split_results: dict[str, object] = {}
        for model, path in _model_prediction_paths(split).items():
            split_results[model] = evaluate_prediction_file(
                PROJECT_ROOT / "data" / "processed" / "splits" / f"{split}_features.csv",
                path,
            )
        ensemble = _write_ensemble_outputs(split, reference)
        split_results["ensemble"] = evaluate_prediction_file(
            PROJECT_ROOT / "data" / "processed" / "splits" / f"{split}_features.csv",
            Path(ensemble["path"]),
        )
        split_results["ensemble"]["agreement"] = ensemble["agreement"]
        results["splits"][split] = split_results

    for model in MODEL_ORDER:
        results["splits"]["test"][model]["inference"] = inference[model]
    results["splits"]["test"]["connectivity"] = connectivity
    (PROJECT_ROOT / "artifacts" / "evaluation").mkdir(parents=True, exist_ok=True)
    _write_json(PROJECT_ROOT / "artifacts" / "evaluation" / "stage9_test_results.json", results)
    (PROJECT_ROOT / "reports" / "stage9_test_evaluation_report.md").write_text(_report(results["splits"]), encoding="utf-8")
    print(json.dumps({"test_rows": len(test_rows), "connectivity": connectivity, "inference": inference}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
