"""OpenAI Responses API zero-shot baseline for consecutive medical-record pages."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pydantic_core import ValidationError as PydanticValidationError
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOTENV_PATH = PROJECT_ROOT / ".env"
DOTENV_DETECTED = DOTENV_PATH.is_file()
load_dotenv(dotenv_path=DOTENV_PATH, override=True)
DEFAULT_MODEL_NAME = "gpt-5.6-luna"
MODEL_NAME = (os.getenv("OPENAI_MODEL") or DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
SDK_VERSION = "3.76.1"
TARGET_COLUMN = "actual_boundary_label"
IDENTITY_COLUMNS = ("document_id", "pdf_file", "pair_id", "page_a", "page_b")
PREDICTION_COLUMNS = IDENTITY_COLUMNS + (
    TARGET_COLUMN,
    "predicted_boundary_label",
    "confidence",
    "reason",
    "inference_latency_seconds",
    "response_valid",
    "error_category",
    "error_metadata",
)
EXPECTED_SPLIT_SIZES = {"train": 157, "validation": 24}
MAX_TRANSIENT_RETRIES = 2

_FORBIDDEN_FIELD_RE = re.compile(
    r"^(patient|mrn|dob|sex|encounter\s*id|visit\s*(number|no)|start\s*page|end\s*page|total\s*visits?)\s*:",
    re.IGNORECASE,
)
_PAGE_MARKER_RE = re.compile(r"^page\s+\d+\s*$", re.IGNORECASE)

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "boundary": {"type": "integer", "enum": [0, 1]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["boundary", "confidence", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class PairExample:
    document_id: str
    pdf_file: str
    pair_id: str
    page_a: int
    page_b: int
    text_a: str
    text_b: str
    label: int


@dataclass(frozen=True)
class Prediction:
    boundary: int | None
    confidence: float | None
    reason: str
    latency_seconds: float
    response_valid: bool
    error_category: str | None
    usage: dict[str, int | None]
    error_metadata: dict[str, object] | None = None


def load_page_text(path: Path) -> dict[tuple[str, int], str]:
    pages: dict[tuple[str, int], str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["document_id"], int(row["page_number"]))
            if key in pages:
                raise ValueError(f"Duplicate page text identity: {key}")
            pages[key] = str(row["page_text"])
    return pages


def load_pair_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = (*IDENTITY_COLUMNS, TARGET_COLUMN)
    if not rows or any(column not in rows[0] for column in required):
        raise ValueError(f"Unexpected pair columns in {path}")
    return rows


def visible_prompt_text(page_text: str) -> str:
    """Remove prohibited identity and ground-truth fields before prompting."""
    kept: list[str] = []
    skip_next_value = False
    for raw_line in page_text.splitlines():
        line = raw_line.strip()
        if skip_next_value:
            skip_next_value = False
            if line and ":" not in line:
                continue
        if _PAGE_MARKER_RE.fullmatch(line) or _FORBIDDEN_FIELD_RE.match(line):
            skip_next_value = bool(line.endswith(":"))
            continue
        kept.append(raw_line)
    return "\n".join(kept).strip()


def build_pair_examples(rows: Iterable[dict[str, str]], pages: dict[tuple[str, int], str]) -> list[PairExample]:
    examples: list[PairExample] = []
    seen_pairs: set[tuple[str, int, int]] = set()
    for row in rows:
        document_id = row["document_id"]
        page_a, page_b = int(row["page_a"]), int(row["page_b"])
        identity = (document_id, page_a, page_b)
        if identity in seen_pairs:
            raise ValueError(f"Duplicate page pair: {identity}")
        seen_pairs.add(identity)
        if page_a == page_b:
            raise ValueError(f"Pair does not contain exactly two distinct pages: {identity}")
        key_a, key_b = (document_id, page_a), (document_id, page_b)
        if key_a not in pages or key_b not in pages:
            raise ValueError(f"Missing page text for {identity}")
        label = int(row[TARGET_COLUMN])
        if label not in (0, 1):
            raise ValueError(f"Non-binary label for {identity}")
        examples.append(PairExample(document_id, row["pdf_file"], row["pair_id"], page_a, page_b, pages[key_a], pages[key_b], label))
    return examples


def build_prompt(example: PairExample) -> str:
    return f"""Classify whether Page B starts a new medical visit compared with Page A.

Return only a JSON object with exactly these fields:
{{"boundary": 0, "confidence": 0.95, "reason": "Brief explanation based only on visible page text."}}

Definitions:
- boundary 0: Page B continues the same visit.
- boundary 1: Page B begins a new visit.

Consider combined evidence such as encounter-date changes, provider or department changes, page-number resets, header or encounter transitions, and continuity of the clinical narrative.
A date change alone or a provider change alone does not prove a new visit. Missing information does not automatically indicate a new visit. Do not invent information or assume every page starts a new visit.

Page A:
{visible_prompt_text(example.text_a)}

Page B:
{visible_prompt_text(example.text_b)}"""


def require_api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY")
    if not value or not value.strip():
        raise RuntimeError("OPENAI_API_KEY is unavailable in the current process")
    return value


def configuration_status() -> dict[str, object]:
    """Return non-secret configuration facts for diagnostics and tests."""
    return {
        "dotenv_detected": DOTENV_DETECTED,
        "api_key_present": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
        "model": MODEL_NAME,
    }


def create_client() -> OpenAI:
    return OpenAI(api_key=require_api_key(), max_retries=0)


def _response_format() -> dict[str, Any]:
    return {
        "format": {
            "type": "json_schema",
            "name": "visit_boundary",
            "strict": True,
            "schema": RESPONSE_SCHEMA,
        }
    }


def _response_request(client: Any, prompt: str) -> Any:
    return client.responses.create(
        model=MODEL_NAME,
        input=prompt,
        text=_response_format(),
    )


def _safe_usage(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}
    values: dict[str, int | None] = {}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        value = getattr(usage, field, None)
        values[field] = int(value) if isinstance(value, int) and not isinstance(value, bool) else None
    return values


class RefusalResponseError(ValueError):
    """The model refused the requested structured output."""


class IncompleteResponseError(ValueError):
    """The model response was incomplete or missing output text."""


def _extract_response_text(response: Any) -> str:
    if getattr(response, "status", None) == "incomplete":
        raise IncompleteResponseError("OpenAI response was incomplete")
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) == "refusal":
                raise RefusalResponseError("OpenAI response was refused")
    raise IncompleteResponseError("OpenAI response did not contain output text")


def parse_response(response: Any) -> tuple[dict[str, Any], dict[str, int | None]]:
    text = _extract_response_text(response)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("OpenAI response was not valid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {"boundary", "confidence", "reason"}:
        raise ValueError("OpenAI response fields do not match the required schema")
    boundary, confidence, reason = payload["boundary"], payload["confidence"], payload["reason"]
    if type(boundary) is not int or boundary not in (0, 1):
        raise ValueError("OpenAI boundary must be integer 0 or 1")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence)) or not 0 <= float(confidence) <= 1:
        raise ValueError("OpenAI confidence must be numeric and between 0 and 1")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("OpenAI reason must be a non-empty string")
    return {"boundary": boundary, "confidence": float(confidence), "reason": reason.strip()}, _safe_usage(response)


def classify_error(error: BaseException) -> str:
    if isinstance(error, (PydanticValidationError, ValueError)):
        if isinstance(error, RefusalResponseError):
            return "refusal"
        if isinstance(error, IncompleteResponseError):
            return "incomplete_response"
        return "local_schema_validation"
    name = type(error).__name__.lower()
    message = str(error).lower()
    status_code = getattr(error, "status_code", None)
    if "authentication" in name or "invalidapikey" in name or "invalid api key" in message or "api key" in message and "invalid" in message or status_code == 401:
        return "authentication"
    if "permission" in name or "notfound" in name or ("model" in message and "access" in message) or status_code in (403, 404):
        return "permission_or_model_access"
    if "ratelimit" in name or status_code == 429:
        return "rate_limit"
    if status_code == 402 or any(term in message for term in ("quota", "billing", "insufficient credit", "insufficient_quota")):
        return "quota_or_billing"
    if "timeout" in name or "timed out" in message or "connection" in name or "network" in message:
        return "network_or_timeout"
    return "api_error"


def safe_error_metadata(error: BaseException) -> dict[str, object]:
    """Extract only non-secret diagnostic fields from an API exception."""
    status_code = getattr(error, "status_code", None)
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        status_code = None
    code = getattr(error, "code", None)
    if not isinstance(code, str):
        code = None
    error_type = getattr(error, "type", None)
    if not isinstance(error_type, str):
        error_type = None
    request_id = getattr(error, "request_id", None)
    if not isinstance(request_id, str):
        request_id = None
    return {
        "exception_class": type(error).__name__,
        "http_status_code": status_code,
        "openai_error_code": code,
        "openai_error_type": error_type,
        "request_id": request_id,
    }


def _is_retryable(category: str) -> bool:
    return category in {"network_or_timeout", "rate_limit"}


def predict_one(client: Any, example: PairExample) -> Prediction:
    started = time.perf_counter()
    last_error: BaseException | None = None
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        try:
            response = _response_request(client, build_prompt(example))
            parsed, usage = parse_response(response)
            return Prediction(parsed["boundary"], parsed["confidence"], parsed["reason"], time.perf_counter() - started, True, None, usage)
        except Exception as exc:
            last_error = exc
            if not _is_retryable(classify_error(exc)) or attempt >= MAX_TRANSIENT_RETRIES:
                break
    assert last_error is not None
    return Prediction(
        None,
        None,
        "Prediction unavailable",
        time.perf_counter() - started,
        False,
        classify_error(last_error),
        {"input_tokens": None, "output_tokens": None, "total_tokens": None},
        safe_error_metadata(last_error),
    )


def predict_examples(client: Any, examples: Iterable[PairExample]) -> list[Prediction]:
    return [predict_one(client, example) for example in examples]


def prediction_rows(examples: list[PairExample], predictions: list[Prediction]) -> list[dict[str, Any]]:
    if len(examples) != len(predictions):
        raise ValueError("Prediction count does not match example count")
    rows: list[dict[str, Any]] = []
    for example, prediction in zip(examples, predictions, strict=True):
        rows.append({
            **{column: getattr(example, column) for column in IDENTITY_COLUMNS},
            TARGET_COLUMN: example.label,
            "predicted_boundary_label": prediction.boundary if prediction.response_valid else "",
            "confidence": prediction.confidence if prediction.response_valid else "",
            "reason": prediction.reason,
            "inference_latency_seconds": prediction.latency_seconds,
            "response_valid": prediction.response_valid,
            "error_category": prediction.error_category or "",
            "error_metadata": json.dumps(prediction.error_metadata, sort_keys=True) if prediction.error_metadata else "",
        })
    return rows


def evaluate_predictions(labels: np.ndarray, predictions: list[Prediction]) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int32)
    valid = [prediction for prediction in predictions if prediction.response_valid]
    predicted = np.asarray([prediction.boundary for prediction in valid], dtype=np.int32)
    valid_labels = labels[np.asarray([prediction.response_valid for prediction in predictions], dtype=bool)]
    metrics: dict[str, Any] = {
        "count": int(len(labels)),
        "valid_predictions": int(len(valid)),
        "invalid_predictions": int(len(predictions) - len(valid)),
        "prediction_coverage": float(len(valid) / len(labels)) if len(labels) else 0.0,
        "average_latency_seconds": float(np.mean([prediction.latency_seconds for prediction in predictions])) if predictions else 0.0,
        "confusion_matrix": None,
        "classification_report": None,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "roc_auc": None,
        "usage": {"input_tokens": None, "output_tokens": None, "total_tokens": None},
        "error_counts": {},
    }
    for prediction in predictions:
        if prediction.error_category:
            metrics["error_counts"][prediction.error_category] = metrics["error_counts"].get(prediction.error_category, 0) + 1
        for key, value in prediction.usage.items():
            if value is not None:
                metrics["usage"][key] = (metrics["usage"][key] or 0) + value
    if valid:
        metrics.update({
            "accuracy": float(accuracy_score(valid_labels, predicted)),
            "precision": float(precision_score(valid_labels, predicted, zero_division=0)),
            "recall": float(recall_score(valid_labels, predicted, zero_division=0)),
            "f1": float(f1_score(valid_labels, predicted, zero_division=0)),
            "confusion_matrix": confusion_matrix(valid_labels, predicted, labels=[0, 1]).tolist(),
            "classification_report": classification_report(valid_labels, predicted, labels=[0, 1], zero_division=0),
        })
        confidences = np.asarray([prediction.confidence for prediction in valid], dtype=np.float64)
        if len(np.unique(valid_labels)) == 2 and len(np.unique(confidences)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(valid_labels, confidences))
    return metrics
