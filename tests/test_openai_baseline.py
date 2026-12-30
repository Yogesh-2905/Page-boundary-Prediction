"""Mocked Stage 7 OpenAI tests; no network and no test split access."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from dotenv import dotenv_values
from pydantic_core import ValidationError as PydanticValidationError

from src.models.openai_boundary_baseline import (
    MODEL_NAME,
    PairExample,
    Prediction,
    RefusalResponseError,
    classify_error,
    configuration_status,
    evaluate_predictions,
    parse_response,
    predict_examples,
    predict_one,
    prediction_rows,
    require_api_key,
    safe_error_metadata,
)
from scripts.run_openai_baseline import _write_report


class _Response:
    def __init__(self, payload: object = None, *, output_text: str | None = None, status: str = "completed", usage: object = None, output: list[object] | None = None) -> None:
        self.output_text = output_text if output_text is not None else json.dumps(payload)
        self.status = status
        self.usage = usage
        self.output = output or []


class _Responses:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> _Response:
        self.calls.append(kwargs)
        return self.response


class _Client:
    def __init__(self, response: _Response) -> None:
        self.responses = _Responses(response)


class AuthenticationError(Exception):
    status_code = 401
    code = "invalid_api_key"
    type = "authentication_error"
    request_id = "req-auth-test"


class PermissionDeniedError(Exception):
    status_code = 403
    code = "model_not_allowed"
    type = "permission_error"
    request_id = "req-permission-test"


class BadRequestError(Exception):
    status_code = 400
    code = "unsupported_parameter"
    type = "invalid_request_error"
    request_id = "req-bad-request-test"


class RateLimitError(Exception):
    status_code = 429
    code = "rate_limit_exceeded"
    type = "rate_limit_error"
    request_id = "req-rate-test"


class APIError(Exception):
    request_id = "req-generic-test"


class _FailingClient:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.responses = self

    def create(self, **_kwargs: object) -> object:
        raise self.error


class OpenAIBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.example = PairExample(
            "doc", "file.pdf", "pair", 1, 2,
            "Patient: Alice\nDOB: 01/01/2000\nDepartment: Cardiology\nPage 1",
            "Department: Neurology\nPage 2", 0,
        )

    def test_valid_boundary_zero_and_one(self) -> None:
        for boundary in (0, 1):
            with self.subTest(boundary=boundary):
                result, _ = parse_response(_Response({"boundary": boundary, "confidence": 0.5, "reason": "evidence"}))
                self.assertEqual(result["boundary"], boundary)

    def test_invalid_boundary_values_and_boolean_are_rejected(self) -> None:
        for boundary in (2, -1, "0", 0.0, 1.0, True, False, None):
            with self.subTest(boundary=boundary), self.assertRaises(ValueError):
                parse_response(_Response({"boundary": boundary, "confidence": 0.5, "reason": "evidence"}))

    def test_confidence_validation(self) -> None:
        for confidence in (-0.01, 1.01, True, "0.5"):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                parse_response(_Response({"boundary": 0, "confidence": confidence, "reason": "evidence"}))

    def test_structured_request_and_parsing(self) -> None:
        client = _Client(_Response({"boundary": 1, "confidence": 0.8, "reason": "new header"}))
        prediction = predict_one(client, self.example)
        request = client.responses.calls[0]
        self.assertEqual(prediction.boundary, 1)
        self.assertEqual(request["model"], MODEL_NAME)
        self.assertEqual(request["text"]["format"]["type"], "json_schema")
        self.assertTrue(request["text"]["format"]["strict"])
        self.assertNotIn("temperature", request)
        self.assertNotIn("actual_boundary_label", request["input"])
        self.assertNotIn("Alice", request["input"])
        self.assertNotIn("file.pdf", request["input"])

    def test_refusal_and_incomplete_response_handling(self) -> None:
        refusal = _Response(output_text="", output=[SimpleNamespace(content=[SimpleNamespace(type="refusal")])])
        with self.assertRaises(RefusalResponseError):
            parse_response(refusal)
        with self.assertRaises(ValueError):
            parse_response(_Response(output_text="", status="incomplete"))

    def test_error_classification(self) -> None:
        cases = [
            (RuntimeError("invalid api key"), "authentication"),
            (RuntimeError("insufficient_quota"), "quota_or_billing"),
            (RuntimeError("request timed out"), "network_or_timeout"),
            (PydanticValidationError.from_exception_data("Request", []), "local_schema_validation"),
        ]
        for error, category in cases:
            with self.subTest(category=category):
                self.assertEqual(classify_error(error), category)

    def test_safe_error_metadata_covers_api_error_classes_without_sensitive_content(self) -> None:
        cases = [
            (AuthenticationError(), "authentication", 401),
            (PermissionDeniedError(), "permission_or_model_access", 403),
            (BadRequestError(), "api_error", 400),
            (RateLimitError(), "rate_limit", 429),
            (APIError("sensitive prompt must not be captured"), "api_error", None),
        ]
        for error, category, status_code in cases:
            with self.subTest(category=category):
                with patch.object(__import__("src.models.openai_boundary_baseline", fromlist=["MAX_TRANSIENT_RETRIES"]), "MAX_TRANSIENT_RETRIES", 0):
                    prediction = predict_one(_FailingClient(error), self.example)
                self.assertEqual(prediction.error_category, category)
                self.assertIsNotNone(prediction.error_metadata)
                assert prediction.error_metadata is not None
                self.assertEqual(prediction.error_metadata["exception_class"], type(error).__name__)
                self.assertEqual(prediction.error_metadata["http_status_code"], status_code)
                self.assertNotIn("sensitive prompt", repr(prediction.error_metadata))
                self.assertNotIn("authorization", repr(prediction.error_metadata).lower())

    def test_prediction_rows_include_safe_error_metadata(self) -> None:
        error = AuthenticationError()
        with patch.object(__import__("src.models.openai_boundary_baseline", fromlist=["MAX_TRANSIENT_RETRIES"]), "MAX_TRANSIENT_RETRIES", 0):
            prediction = predict_one(_FailingClient(error), self.example)
        rows = prediction_rows([self.example], [prediction])
        self.assertIn("error_metadata", rows[0])
        self.assertIn("invalid_api_key", rows[0]["error_metadata"])

    def test_missing_api_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            require_api_key()

    def test_dotenv_configuration_status_is_non_secret(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-test-key"}, clear=False):
            status = configuration_status()
        self.assertIsInstance(status["dotenv_detected"], bool)
        self.assertTrue(status["api_key_present"])
        self.assertEqual(status["model"], MODEL_NAME)
        self.assertNotIn("synthetic-test-key", repr(status))

    def test_predictor_key_matches_project_dotenv_without_exposing_it(self) -> None:
        from src.models import openai_boundary_baseline as baseline

        dotenv_key = dotenv_values(baseline.DOTENV_PATH).get("OPENAI_API_KEY")
        loaded_key = os.environ.get("OPENAI_API_KEY")
        self.assertTrue(baseline.DOTENV_DETECTED)
        self.assertTrue(isinstance(dotenv_key, str) and dotenv_key)
        self.assertTrue(isinstance(loaded_key, str) and loaded_key)
        self.assertEqual(loaded_key, dotenv_key)

    def test_row_counts_and_one_output_row_per_input(self) -> None:
        predictions = [
            Prediction(0, 0.4, "same", 0.1, True, None, {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}),
            Prediction(None, None, "Prediction unavailable", 0.2, False, "rate_limit", {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
        ]
        rows = prediction_rows([self.example, self.example], predictions)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["response_valid"], False)
        self.assertEqual(rows[1]["error_category"], "rate_limit")

    def test_training_and_validation_counts_without_test_access(self) -> None:
        root = Path(__file__).parents[1]
        pages_path = root / "data" / "processed" / "page_text.jsonl"
        split_dir = root / "data" / "processed" / "splits"
        from src.models.openai_boundary_baseline import build_pair_examples, load_page_text, load_pair_rows
        pages = load_page_text(pages_path)
        self.assertEqual(len(build_pair_examples(load_pair_rows(split_dir / "train_features.csv"), pages)), 157)
        self.assertEqual(len(build_pair_examples(load_pair_rows(split_dir / "validation_features.csv"), pages)), 24)
        script = (root / "scripts" / "run_openai_baseline.py").read_text(encoding="utf-8")
        self.assertNotIn("test_features.csv", script)

    def test_no_real_api_call_in_mocked_batch(self) -> None:
        client = _Client(_Response({"boundary": 0, "confidence": 0.7, "reason": "continuity"}))
        predictions = predict_examples(client, [self.example])
        self.assertEqual(len(predictions), 1)
        self.assertEqual(len(client.responses.calls), 1)

    def test_metrics_report_coverage_and_invalid_count(self) -> None:
        predictions = [
            Prediction(0, 0.2, "same", 0.1, True, None, {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}),
            Prediction(None, None, "Prediction unavailable", 0.2, False, "incomplete_response", {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
        ]
        metrics = evaluate_predictions(np.asarray([0, 1]), predictions)
        self.assertEqual(metrics["valid_predictions"], 1)
        self.assertEqual(metrics["invalid_predictions"], 1)
        self.assertEqual(metrics["prediction_coverage"], 0.5)

    def test_constant_confidence_produces_roc_auc_na(self) -> None:
        predictions = [
            Prediction(0, 0.95, "same", 0.1, True, None, {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
            Prediction(1, 0.95, "new", 0.1, True, None, {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
        ]
        metrics = evaluate_predictions(np.asarray([0, 1]), predictions)
        self.assertIsNone(metrics["roc_auc"])

    def test_varying_confidence_produces_roc_auc(self) -> None:
        predictions = [
            Prediction(0, 0.1, "same", 0.1, True, None, {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
            Prediction(1, 0.9, "new", 0.1, True, None, {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
        ]
        metrics = evaluate_predictions(np.asarray([0, 1]), predictions)
        self.assertEqual(metrics["roc_auc"], 1.0)

    def test_report_includes_roc_auc_and_inference_duration_label(self) -> None:
        predictions = [
            Prediction(0, 0.95, "same", 0.1, True, None, {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
            Prediction(1, 0.95, "new", 0.1, True, None, {"input_tokens": None, "output_tokens": None, "total_tokens": None}),
        ]
        metrics = evaluate_predictions(np.asarray([0, 1]), predictions)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.md"
            _write_report(path, {"train": metrics, "validation": metrics}, 1.25)
            report = path.read_text(encoding="utf-8")
        self.assertIn("ROC-AUC", report)
        self.assertIn("N/A", report)
        self.assertIn("all predictions received the same self-reported confidence", report)
        self.assertIn("total_inference_duration_seconds", report)
        self.assertNotIn("Total execution duration", report)


if __name__ == "__main__":
    unittest.main()
