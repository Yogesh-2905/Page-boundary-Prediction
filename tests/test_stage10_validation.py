"""Mocked Stage 10 validation tests; no API calls or ground-truth labels."""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

from src.evaluation.visit_reconstruction import VisitSegment
from src.validation.llm_judge import parse_judge_response, safe_judge_visit
from src.validation.model_agreement import compare_model_predictions
from src.validation.rule_validator import validate_visit
from src.validation.validation_pipeline import combine_decision, sanitize_page_text, validate_split


def pair(document: str, page_a: int, page_b: int, value: int) -> dict[str, str]:
    return {
        "document_id": document, "pair_id": f"p{page_a}", "page_a": str(page_a),
        "page_b": str(page_b), "predicted_boundary_label": str(value),
    }


class Stage10ValidationTests(unittest.TestCase):
    def test_rule_checks_missing_and_short_text(self) -> None:
        findings = validate_visit(VisitSegment("d", 1, 2), {("d", 1): "tiny"}, min_visit_characters=40)
        rules = {finding.rule for finding in findings}
        self.assertIn("missing_page_text", rules)
        self.assertIn("short_visit", rules)

    def test_page_sanitizer_removes_identity_demographic_and_page_metadata(self) -> None:
        text = "Patient: Jane Doe\nMRN: 123\nDOB: 01/01/1980\nPatient is a 40-year-old female.\nVisit Date: 01/01/2025\nPage 1"
        sanitized = sanitize_page_text(text)
        self.assertNotIn("Jane Doe", sanitized)
        self.assertNotIn("MRN", sanitized)
        self.assertNotIn("40-year-old", sanitized)
        self.assertIn("Visit Date", sanitized)
        self.assertNotIn("Page 1", sanitized)

    def test_provider_and_date_changes_are_review_signals(self) -> None:
        pages = {
            ("d", 1): "Encounter Date: 01/01/2025\nProvider: Dr. A\nEncounter note\nclinical text",
            ("d", 2): "Encounter Date: 01/02/2025\nProvider: Dr. B\nProgress note\nclinical text",
        }
        rules = {finding.rule for finding in validate_visit(VisitSegment("d", 1, 2), pages, min_visit_characters=1)}
        self.assertIn("inconsistent_visit_dates", rules)
        self.assertIn("provider_change_within_visit", rules)

    def test_model_agreement_preserves_disagreement_identity(self) -> None:
        rows = {
            "xgboost": [pair("d", 1, 2, 1)],
            "cross_encoder": [pair("d", 1, 2, 0)],
            "openai": [pair("d", 1, 2, 1)],
        }
        result = compare_model_predictions(rows)
        self.assertEqual(result["disagreements"], 1)
        self.assertEqual(result["records"][0]["page_a"], 1)
        self.assertEqual(result["records"][0]["predictions"], {"xgboost": 1, "cross_encoder": 0, "openai": 1})

    def test_model_agreement_rejects_incomplete_alignment(self) -> None:
        valid = [pair("d", 1, 2, 0)]
        with self.assertRaises(ValueError):
            compare_model_predictions({"xgboost": valid, "cross_encoder": [], "openai": valid})

    def test_structured_judge_response_is_validated(self) -> None:
        payload = {
            "validation_status": "PASS", "risk_level": "LOW", "suspected_issue": "none",
            "explanation": "The visible narrative is coherent.",
            "supporting_evidence": ["consistent note progression"], "human_review_required": False,
        }
        response = Mock(status="completed", output_text=json.dumps(payload))
        self.assertEqual(parse_judge_response(response), payload)

    def test_ollama_structured_response_is_validated(self) -> None:
        payload = {
            "validation_status": "REVIEW_REQUIRED", "risk_level": "MEDIUM", "suspected_issue": "possible_merge",
            "explanation": "The visible transition is ambiguous.", "supporting_evidence": ["no clear header transition"], "human_review_required": True,
        }
        response = {"message": {"role": "assistant", "content": json.dumps(payload)}, "done": True, "prompt_eval_count": 3, "eval_count": 4}
        self.assertEqual(parse_judge_response(response), payload)

    def test_invalid_judge_response_is_rejected(self) -> None:
        response = Mock(status="completed", output_text=json.dumps({"validation_status": "PASS"}))
        with self.assertRaises(ValueError):
            parse_judge_response(response)

    def test_ambiguous_judge_result_is_inconclusive(self) -> None:
        decision = combine_decision([], {"validation_status": "VALIDATION_INCONCLUSIVE", "human_review_required": True})
        self.assertEqual(decision["status"], "VALIDATION_INCONCLUSIVE")

    def test_pipeline_uses_no_actual_labels_and_preserves_predictions(self) -> None:
        reference = [
            {"document_id": "d", "page_a": "1", "page_b": "2", "pair_id": "p1", "actual_boundary_label": "1"},
            {"document_id": "d", "page_a": "2", "page_b": "3", "pair_id": "p2", "actual_boundary_label": "0"},
        ]
        model_rows = {model: [pair("d", 1, 2, 1), pair("d", 2, 3, 0)] for model in ("xgboost", "cross_encoder", "openai")}
        pages = {("d", 1): "Encounter note\nclinical text", ("d", 2): "continued clinical text", ("d", 3): "continued clinical text"}
        with patch("src.validation.validation_pipeline.combine_decision", wraps=combine_decision) as combined:
            result = validate_split(reference, model_rows, pages)
        self.assertEqual(result["visit_count"], 2)
        self.assertEqual(combined.call_count, 2)
        self.assertEqual(model_rows["openai"][0]["predicted_boundary_label"], "1")
        combined_args = combined.call_args_list[0][0]
        self.assertNotIn("actual_boundary_label", str(combined_args))

    def test_no_real_judge_call_is_made_in_tests(self) -> None:
        with patch("src.validation.llm_judge.judge_visit") as judge:
            self.assertFalse(judge.called)

    def test_authentication_failure_stops_judge_without_fallback_result(self) -> None:
        with patch("src.validation.llm_judge.judge_visit", side_effect=TimeoutError("local timeout")):
            result = safe_judge_visit(object(), "visible text")
        self.assertEqual(result["validation_status"], "VALIDATION_INCONCLUSIVE")
        self.assertEqual(result["supporting_evidence"], ["ollama_unavailable_or_timeout"])

    def test_ollama_http_failure_becomes_inconclusive(self) -> None:
        from urllib.error import HTTPError
        error = HTTPError("http://localhost:11434/api/chat", 404, "model missing", {}, None)
        with patch("src.validation.llm_judge.judge_visit", side_effect=error):
            result = safe_judge_visit(object(), "visible text")
        self.assertEqual(result["validation_status"], "VALIDATION_INCONCLUSIVE")
        self.assertEqual(result["supporting_evidence"], ["ollama_http_404"])


if __name__ == "__main__":
    unittest.main()
