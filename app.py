"""Streamlit interface for the Capstone 3 boundary and validation workflow.

Model-specific imports and inference are intentionally lazy: importing this
module is safe for tests and does not load models, PDFs, APIs, or Ollama.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DOTENV_PATH = PROJECT_ROOT / ".env"
DOTENV_LOAD_ERROR: str | None = None
try:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)
except Exception as exc:  # noqa: BLE001 - surface only safe configuration metadata.
    DOTENV_LOAD_ERROR = f"{type(exc).__name__}: project-root .env could not be loaded"

PREDICTION_DIR = PROJECT_ROOT / "artifacts" / "predictions"
MONITORING_DB = PROJECT_ROOT / "artifacts" / "monitoring" / "monitoring.sqlite"
STAGE15_PATH = PROJECT_ROOT / "artifacts" / "reports" / "stage15_validation_results.json"
STAGE10B_PATH = PROJECT_ROOT / "artifacts" / "reports" / "stage10b_local_validation_results.json"
SEGMENTATION_PATH = PROJECT_ROOT / "artifacts" / "evaluation" / "visit_segmentation_results.json"
STAGE9_PATH = PROJECT_ROOT / "artifacts" / "evaluation" / "stage9_test_results.json"
PAGE_TEXT_PATH = PROJECT_ROOT / "data" / "processed" / "page_text.jsonl"


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON artifact, returning ``default`` only when it is absent."""
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_value(value: Any) -> Any:
    """Render unavailable metrics consistently without replacing them with zero."""
    if value is None:
        return "N/A"
    if isinstance(value, Mapping) and value.get("status") == "N/A":
        return "N/A"
    return value


def _load_classification_metrics(report_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Read the available train/validation classification values from the consolidated report."""
    model_names = ("XGBoost", "Cross-Encoder", "OpenAI GPT-4o-mini")
    metrics = {
        model: {
            split: {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "roc_auc": None,
            }
            for split in ("train", "validation")
        }
        for model in model_names
    }
    if not report_path.exists():
        return metrics

    in_context_table = False
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if line.strip().lower() == "## train and validation classification context":
            in_context_table = True
            continue
        if in_context_table and line.startswith("## "):
            break
        if not in_context_table or not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 5 or cells[0].lower() == "model":
            continue
        model_label = cells[0]
        model = (
            "XGBoost"
            if model_label == "XGBoost"
            else "Cross-Encoder"
            if model_label == "Cross-Encoder"
            else "OpenAI GPT-4o-mini"
            if model_label == "Historical OpenAI baseline"
            else None
        )
        if model is None:
            continue
        metrics[model]["train"]["f1"] = cells[1]
        metrics[model]["validation"]["f1"] = cells[2]
        metrics[model]["train"]["roc_auc"] = cells[3]
        metrics[model]["validation"]["roc_auc"] = cells[4]
    return metrics


def load_synthetic_dashboard(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load only existing aggregate evaluation artifacts for the dashboard."""
    segmentation = read_json(root / "artifacts" / "evaluation" / "visit_segmentation_results.json", {})
    stage9 = read_json(root / "artifacts" / "evaluation" / "stage9_test_results.json", {})
    stage10b = read_json(root / "artifacts" / "reports" / "stage10b_local_validation_results.json", {})
    stage15 = read_json(root / "artifacts" / "reports" / "stage15_validation_results.json", {})
    split_sizes: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        rows = read_csv_rows(root / "data" / "splits" / f"{split}.csv")
        split_sizes[split] = {"rows": len(rows), "documents": len({row.get("document_id") for row in rows})}
    classification_metrics = _load_classification_metrics(root / "reports" / "boundary_prediction_evaluation.md")
    return {
        "dataset": {"pdfs": 30, "pages": 241, "visits": 122},
        "splits": split_sizes,
        "boundary_metrics": {
            split: {
                model: payload.get("aggregate", {})
                for model, payload in stage9.get("splits", {}).get(split, {}).items()
                if isinstance(payload, Mapping)
            }
            for split in ("train", "validation", "test")
        },
        "classification_metrics": classification_metrics,
        "segmentation": segmentation,
        "stage9": stage9,
        "stage10b": stage10b,
        "stage15": stage15,
    }


def validate_uploaded_pdf(uploaded_file: Any) -> tuple[bool, str]:
    """Validate a Streamlit upload without reading clinical content."""
    if uploaded_file is None:
        return False, "No PDF was selected."
    name = str(getattr(uploaded_file, "name", ""))
    if Path(name).suffix.lower() != ".pdf":
        return False, "Only PDF files are accepted."
    size = getattr(uploaded_file, "size", None)
    if isinstance(size, int) and size <= 0:
        return False, "The uploaded PDF is empty."
    return True, "PDF accepted for temporary processing."


def model_availability(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Report local artifact/config availability without exposing credentials."""
    return {
        "xgboost": (root / "artifacts" / "models" / "xgboost_baseline.json").exists(),
        "cross_encoder": (root / "artifacts" / "models" / "cross_encoder_boundary" / "config.json").exists(),
        "openai_key_present": bool(os.environ.get("OPENAI_API_KEY", "").strip()) and DOTENV_LOAD_ERROR is None,
        "openai_model": (os.environ.get("OPENAI_MODEL") or "gpt-5.6-luna").strip() or "gpt-5.6-luna",
        "openai_config_error": DOTENV_LOAD_ERROR,
        "ollama_configured": True,
    }


def pdf_backend_status() -> tuple[bool, str]:
    """Check the PyMuPDF backend used by the existing extractor."""
    try:
        import pymupdf
        return True, str(getattr(pymupdf, "__version__", "installed"))
    except ImportError:
        try:
            import fitz
            return True, str(getattr(fitz, "__version__", "installed"))
        except ImportError:
            return False, "PyMuPDF is not installed in the active project environment."


def _unlabeled_pair_rows(page_count: int, pdf_name: str) -> list[dict[str, str]]:
    """Build live-only pair identities; the placeholder target is never used as input."""
    return [
        {
            "document_id": "uploaded_document",
            "pdf_file": pdf_name,
            "pair_id": f"uploaded_document_p{page:03d}_p{page + 1:03d}",
            "page_a": str(page),
            "page_b": str(page + 1),
            "actual_boundary_label": "0",
        }
        for page in range(1, page_count)
    ]


def _load_uploaded_pages(pdf_path: Path, pdf_name: str) -> tuple[list[dict[str, Any]], dict[tuple[str, int], str]]:
    from src.data_extraction.pdf_text_extractor import DocumentMapping, extract_documents

    result = extract_documents(pdf_path.parent, [DocumentMapping("uploaded_document", pdf_name)])
    pages = {(row["document_id"], int(row["page_number"])): str(row["page_text"]) for row in result.records}
    return result.records, pages


def _run_boundary_models(
    rows: list[dict[str, str]],
    pages: Mapping[tuple[str, int], str],
    pdf_name: str,
) -> dict[str, list[dict[str, Any]]]:
    from src.feature_engineering.page_pair_features import PageText, generate_feature_rows, load_offline_embedding_model
    from src.models.cross_encoder_boundary import build_pair_examples, load_offline_cross_encoder, predict_probabilities
    from src.models.xgboost_baseline import FEATURE_COLUMNS, create_baseline_model

    feature_pages = {
        key: PageText("uploaded_document", pdf_name, key[1], text) for key, text in pages.items()
    }
    embedding_model = load_offline_embedding_model()
    feature_rows = generate_feature_rows(rows, feature_pages, embedding_model)
    xgb = create_baseline_model()
    xgb.load_model(PROJECT_ROOT / "artifacts" / "models" / "xgboost_baseline.json")
    features = [[float(row[column]) for column in FEATURE_COLUMNS] for row in feature_rows]
    xgb_labels = xgb.predict(features).astype(int).tolist()
    xgb_rows = [{**row, "predicted_boundary_label": label} for row, label in zip(rows, xgb_labels, strict=True)]

    cross_model = load_offline_cross_encoder(model_path=PROJECT_ROOT / "artifacts" / "models" / "cross_encoder_boundary")
    examples = build_pair_examples(rows, dict(pages))
    cross_probabilities = predict_probabilities(cross_model, examples)
    cross_rows = [{**row, "predicted_boundary_label": int(probability >= 0.5)} for row, probability in zip(rows, cross_probabilities, strict=True)]
    return {"xgboost": xgb_rows, "cross_encoder": cross_rows}


def _run_openai(rows: list[dict[str, str]], pages: dict[tuple[str, int], str]) -> list[dict[str, Any]]:
    from src.models.openai_boundary_baseline import build_pair_examples, create_client, predict_examples, prediction_rows

    examples = build_pair_examples(rows, pages)
    predictions = predict_examples(create_client(), examples)
    return prediction_rows(examples, predictions)


def _compare_available_models(model_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Compare aligned available models without treating missing models as predictions."""
    order = tuple(model for model in ("xgboost", "cross_encoder", "openai") if model in model_rows)
    missing = [model for model in ("xgboost", "cross_encoder", "openai") if model not in model_rows]
    if len(order) < 2:
        return {"pairs": 0, "all_agree": 0, "disagreements": 0, "records": [], "unresolved": True, "available_models": list(order), "missing_models": missing}
    if len(order) == 3:
        from src.validation.model_agreement import compare_model_predictions

        comparison = compare_model_predictions(model_rows)
        comparison["unresolved"] = bool(comparison["disagreements"])
        comparison["available_models"] = list(order)
        comparison["missing_models"] = []
        return comparison
    maps = {model: {(row["document_id"], int(row["page_a"]), int(row["page_b"])): int(row["predicted_boundary_label"]) for row in model_rows[model]} for model in order}
    expected = set(maps[order[0]])
    if any(set(values) != expected for values in maps.values()):
        raise ValueError("Available boundary model prediction coverage does not align")
    records = []
    all_agree = 0
    for pair in sorted(expected):
        predictions = {model: maps[model][pair] for model in order}
        if len(set(predictions.values())) == 1:
            all_agree += 1
        else:
            records.append({"document_id": pair[0], "page_a": pair[1], "page_b": pair[2], "predictions": predictions, "agreement_type": "two_to_one_disagreement" if len(order) == 3 else "two_model_disagreement"})
    return {"pairs": len(expected), "all_agree": all_agree, "disagreements": len(records), "records": records, "unresolved": bool(records), "available_models": list(order), "missing_models": missing}


def _majority_rows(model_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    order = tuple(model for model in ("xgboost", "cross_encoder", "openai") if model in model_rows)
    if len(order) < 2:
        raise ValueError("At least two boundary models are required for an ensemble")
    maps = {model: {(row["document_id"], int(row["page_a"]), int(row["page_b"])): int(row["predicted_boundary_label"]) for row in model_rows[model]} for model in order}
    keys = sorted(maps[order[0]])
    if any(set(values) != set(keys) for values in maps.values()):
        raise ValueError("Available boundary model prediction coverage does not align")
    output: list[dict[str, Any]] = []
    for key in keys:
        base = next(row for row in model_rows[order[0]] if (row["document_id"], int(row["page_a"]), int(row["page_b"])) == key)
        values = [maps[model][key] for model in order]
        resolved = len(set(values)) == 1 if len(order) == 2 else True
        output.append({**base, "predicted_boundary_label": values[0] if resolved else None, "ensemble_resolved": resolved, "model_predictions": dict(zip(order, values, strict=True))})
    return output


def run_local_stage14_judge(
    client: Any,
    visit_text: str,
    adjacent_context: Sequence[str] = (),
    disagreement_evidence: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """Call the existing Stage 14 safe wrapper; failures remain inconclusive."""
    from src.validation.llm_judge_stage14 import safe_judge_visit_stage14

    return safe_judge_visit_stage14(client, visit_text, adjacent_context, disagreement_evidence)


def _process_uploaded_pdf(uploaded_file: Any, progress: Any = None) -> dict[str, Any]:
    """Run live processing using existing modules; no ground-truth file is read."""
    valid, message = validate_uploaded_pdf(uploaded_file)
    if not valid:
        raise ValueError(message)
    with tempfile.TemporaryDirectory(prefix="capstone3_upload_") as temp_dir:
        pdf_name = Path(str(uploaded_file.name)).name
        pdf_path = Path(temp_dir) / pdf_name
        pdf_path.write_bytes(uploaded_file.getvalue())
        records, pages = _load_uploaded_pages(pdf_path, pdf_name)
        page_count = len(records)
        rows = _unlabeled_pair_rows(page_count, pdf_name)
        from src.validation.validation_pipeline import sanitize_page_text
        model_pages = {key: sanitize_page_text(value) for key, value in pages.items()}
        if progress:
            progress(0.2, "Extracted page text; loading local boundary models")
        models = _run_boundary_models(rows, model_pages, pdf_name)
        errors: list[str] = []
        availability = model_availability()
        if availability["openai_config_error"]:
            errors.append(f"OpenAI unavailable: {availability['openai_config_error']}")
        elif availability["openai_key_present"]:
            try:
                candidate = _run_openai(rows, model_pages)
                if not candidate or not all(row.get("response_valid", True) and row.get("predicted_boundary_label") in (0, 1) for row in candidate):
                    errors.append("OpenAI unavailable: one or more predictions were invalid; no OpenAI predictions were used")
                else:
                    models["openai"] = candidate
            except Exception as exc:  # credentials/errors are shown without secret data
                errors.append(f"OpenAI unavailable: {type(exc).__name__}")
        else:
            errors.append("OpenAI unavailable: project-root .env did not provide OPENAI_API_KEY")
        if len(models) < 2:
            incomplete = {"pdf_name": pdf_name, "page_count": page_count, "models": models, "errors": errors + ["At least two aligned boundary models are required for reconstruction."], "status": "incomplete"}
            incomplete["run_id"] = _record_live_run(incomplete)
            return incomplete
        from src.evaluation.visit_reconstruction import PagePair, reconstruct_document_segments
        from src.validation.rule_validator import validate_boundaries, validate_visit
        from src.validation.validation_pipeline import combine_decision
        from src.validation.llm_judge import create_client as create_ollama_client

        agreement = _compare_available_models(models)
        ensemble = _majority_rows(models)
        unresolved = [row for row in ensemble if not row.get("ensemble_resolved", True)]
        if unresolved:
            incomplete = {"pdf_name": pdf_name, "page_count": page_count, "models": models, "ensemble": ensemble, "agreement": agreement, "errors": errors + [f"{len(unresolved)} page pairs have unresolved two-model disagreement; no visit reconstruction was created."], "status": "incomplete"}
            incomplete["run_id"] = _record_live_run(incomplete)
            return incomplete
        pair_objects = [PagePair("uploaded_document", int(row["page_a"]), int(row["page_b"]), 0) for row in rows]
        boundaries = {(row["document_id"], int(row["page_a"]), int(row["page_b"])): int(row["predicted_boundary_label"]) for row in ensemble}
        segments = reconstruct_document_segments("uploaded_document", pair_objects, boundaries)
        clean_pages = model_pages
        judge_client = create_ollama_client()
        visits: list[dict[str, Any]] = []
        for index, segment in enumerate(segments):
            boundary_findings = validate_boundaries("uploaded_document", segments, clean_pages)
            local_boundary_findings = [item for item in boundary_findings if f"boundary_before_page={segment.start_page}" in item.evidence]
            findings = validate_visit(segment, clean_pages) + local_boundary_findings
            visit_text = "\n\n".join(clean_pages.get(("uploaded_document", page), "") for page in range(segment.start_page, segment.end_page + 1))
            adjacent = []
            if index:
                adjacent.append(clean_pages.get(("uploaded_document", segments[index - 1].end_page), ""))
            if index + 1 < len(segments):
                adjacent.append(clean_pages.get(("uploaded_document", segments[index + 1].start_page), ""))
            relevant_disagreements = [
                record for record in agreement["records"]
                if segment.start_page <= int(record["page_b"]) <= segment.end_page
                or (segment.start_page <= int(record["page_a"]) <= segment.end_page)
            ]
            judge = run_local_stage14_judge(judge_client, visit_text, adjacent, relevant_disagreements)
            visits.append({"start_page": segment.start_page, "end_page": segment.end_page, "page_count": segment.page_count, **combine_decision(findings, judge)})
        result = {"pdf_name": pdf_name, "page_count": page_count, "page_text": {str(page): text for (_, page), text in pages.items()}, "models": models, "ensemble": ensemble, "agreement": agreement, "visits": visits, "errors": errors, "status": "complete"}
        result["run_id"] = _record_live_run(result)
        return result


def _record_live_run(result: Mapping[str, Any]) -> str:
    from src.monitoring import MonitoringStore, na_metric

    model_summary = {}
    for name, rows in result.get("models", {}).items():
        model_summary[name] = {"prediction_count": len(rows), "predicted_boundary_count": sum(int(row["predicted_boundary_label"]) for row in rows)}
    agreement = result.get("agreement", {})
    visits = result.get("visits", [])
    statuses = Counter(str(visit.get("status")) for visit in visits)
    run_id = f"live-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    with MonitoringStore(MONITORING_DB) as store:
        store.record_run(
            run_id=run_id,
            run_type="live_pdf_processing", document_count=1, visit_count=len(visits),
            model_version="xgboost+cross_encoder+openai+majority", validator_version="qwen3:4b-stage14",
            boundary_summary={"models": model_summary, "agreement_count": agreement.get("all_agree", 0), "disagreement_count": agreement.get("disagreements", 0)},
            validator_summary={"PASS": statuses.get("PASS", 0), "REVIEW_REQUIRED": statuses.get("REVIEW_REQUIRED", 0), "INCONCLUSIVE": statuses.get("VALIDATION_INCONCLUSIVE", 0)},
            human_summary={"reviewed_visit_count": 0, "confirmed_issue_count": 0, "confirmed_no_issue_count": 0, "uncertain_count": 0, "boundary_correction_count": 0, "justified_count": 0, "not_justified_count": 0},
            metrics={"boundary_prediction": {"status": "N/A", "reason": "No live ground-truth labels", "value": None}, "validator_diagnostic": {"error_catch_rate": na_metric("No independent live issue labels")}, "human_ai_agreement": {"status": "N/A", "reason": "No human feedback", "value": None}},
        )
    return run_id


def _render_synthetic_dashboard(st: Any) -> None:
    data = load_synthetic_dashboard()
    st.header("Synthetic Evaluation Dashboard")
    st.warning("These are synthetic-document results and are not proof of real-world generalization.")
    st.metric("Synthetic PDFs", data["dataset"]["pdfs"])
    st.metric("Pages", data["dataset"]["pages"])
    st.metric("Visits", data["dataset"]["visits"])
    st.subheader("Split sizes")
    st.dataframe(data["splits"], use_container_width=True)
    st.subheader("Boundary prediction performance")
    for split, models in data["boundary_metrics"].items():
        if not models:
            continue
        rows = []
        for model, aggregate in models.items():
            rows.append({
                "model": model,
                "accuracy": metric_value(aggregate.get("accuracy")),
                "precision": metric_value(aggregate.get("boundary_precision")),
                "recall": metric_value(aggregate.get("boundary_recall")),
                "F1": metric_value(aggregate.get("boundary_exact", {}).get("f1")),
                "ROC-AUC": "N/A (not stored in segmentation artifact)",
            })
        st.caption(f"{split.title()} split")
        st.dataframe(rows, use_container_width=True)
    st.subheader("Classification metrics from existing model reports")
    classification_rows = []
    for model, splits in data["classification_metrics"].items():
        for split, metrics in splits.items():
            classification_rows.append({"model": model, "split": split, **{key: metric_value(value) for key, value in metrics.items()}})
    st.dataframe(classification_rows, use_container_width=True)
    st.caption("The historical report does not provide classification accuracy/probability metrics for the majority ensemble; unavailable values are shown as N/A.")
    segmentation = data["segmentation"]
    for split, models in segmentation.items():
        st.subheader(f"{split.title()} segmentation")
        rows = []
        for model, payload in models.items():
            aggregate = payload.get("aggregate", {})
            rows.append({"model": model, "documents": aggregate.get("documents_evaluated"), "boundary_f1": metric_value(aggregate.get("boundary_exact", {}).get("f1")), "boundary_f1_±1": metric_value(aggregate.get("boundary_tolerance_1", {}).get("f1")), "Pk": metric_value(aggregate.get("pk")), "WindowDiff": metric_value(aggregate.get("window_diff")), "Pairwise F1": metric_value(aggregate.get("pairwise_f1")), "ARI": metric_value(aggregate.get("ari")), "Visit exact-match": metric_value(aggregate.get("visit_exact_match", {}).get("accuracy"))})
        st.dataframe(rows, use_container_width=True)
    stage15 = data["stage15"]
    if stage15:
        counts = Counter(item.get("stage14", {}).get("validation_status") for item in stage15.get("results", []))
        st.subheader("Stage 10B versus Stage 15 validator")
        st.write({"Stage 10B visits": len(stage15.get("results", [])), "Stage 14 counts": dict(counts)})
    st.info("Stage 12B independent issue assessment: 15 NO_ISSUE, 3 UNCERTAIN, 0 ISSUE_PRESENT. Diagnostic positive-case recall remains unavailable.")


def _render_results(st: Any, result: Mapping[str, Any]) -> None:
    st.header("Boundary Prediction Results")
    if not result:
        st.info("Upload and process a PDF to view boundary predictions.")
        return
    st.write({"document": result.get("pdf_name"), "pages": result.get("page_count"), "status": result.get("status")})
    if result.get("errors"):
        for error in result["errors"]:
            st.error(error)
    if result.get("models"):
        rows = []
        for model, predictions in result["models"].items():
            for row in predictions:
                rows.append({"model": model, "page_pair": f"{row['page_a']}-{row['page_b']}", "boundary": row["predicted_boundary_label"]})
        st.dataframe(rows, use_container_width=True)
    if result.get("ensemble"):
        st.subheader("Majority ensemble")
        st.dataframe([{"page_pair": f"{row['page_a']}-{row['page_b']}", "boundary": row["predicted_boundary_label"], **row.get("model_predictions", {})} for row in result["ensemble"]], use_container_width=True)
    if result.get("agreement"):
        st.write({"all-model agreement": result["agreement"].get("all_agree"), "disagreements": result["agreement"].get("disagreements")})
    for index, visit in enumerate(result.get("visits", []), start=1):
        with st.expander(f"Visit {index}: pages {visit['start_page']}-{visit['end_page']} — {visit.get('status', 'unavailable')}"):
            st.write(visit)
    if result.get("page_text"):
        with st.expander("Extracted page text (local session only)"):
            st.warning("This text is sensitive medical content. It is shown only for this session and is not written to monitoring storage.")
            for page, text in result["page_text"].items():
                st.markdown(f"**Page {page}**")
                st.text(text)


def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError("Streamlit is not installed. Install the project requirements before launching app.py.") from exc

    st.set_page_config(page_title="Capstone 3 | Medical Visit AI", page_icon="🩺", layout="wide")
    st.title("Medical Visit Boundary Prediction & AI Validation")
    st.sidebar.header("Navigation")
    section = st.sidebar.radio("Section", ["Project Overview", "Synthetic Evaluation", "New PDF Processing", "Boundary Results"])
    if section == "Project Overview":
        st.header("Project Overview")
        st.markdown("This application demonstrates page-pair boundary prediction, visit reconstruction, local Qwen validation, human feedback, and aggregate monitoring.")
        st.info("Privacy: live PDF processing uses temporary files. Ground-truth labels are not loaded for uploads, and raw medical text is not written to the monitoring database.")
        st.subheader("Model availability")
        st.json(model_availability())
        backend_ok, backend_version = pdf_backend_status()
        st.write({"PyMuPDF available": backend_ok, "PyMuPDF version": backend_version})
    elif section == "Synthetic Evaluation":
        _render_synthetic_dashboard(st)
    elif section == "New PDF Processing":
        st.header("New PDF Processing")
        st.warning("Only process documents you are authorized to use. Extracted medical text is displayed locally and is not persisted by monitoring.")
        upload = st.file_uploader("Upload one medical PDF", type=["pdf"])
        if st.button("Process PDF", disabled=upload is None):
            with st.status("Processing uploaded PDF", expanded=True) as status:
                try:
                    result = _process_uploaded_pdf(upload, lambda _value, message: status.write(message))
                    st.session_state["latest_result"] = result
                    status.update(label="Processing complete", state="complete")
                except Exception as exc:
                    status.update(label="Processing failed", state="error")
                    st.error(f"Processing failed safely: {type(exc).__name__}: {exc}")
    elif section == "Boundary Results":
        result = st.session_state.get("latest_result", {})
        _render_results(st, result)


if __name__ == "__main__":
    main()
