"""Stage 10B mocked tests; no Ollama calls or ground-truth inputs."""

from __future__ import annotations

import json
import unittest
import urllib.error
from unittest.mock import Mock

from src.validation.llm_judge_stage10b import build_judge_prompt_stage10b, safe_judge_visit_stage10b
from src.validation.validation_pipeline import combine_decision, sanitize_page_text
from src.validation.validation_pipeline_stage10b import _ensemble_and_agreement, disagreement_context_for_visit
from src.evaluation.visit_reconstruction import VisitSegment


def row(document: str, page_a: int, page_b: int, value: int) -> dict[str, str]:
    return {"document_id": document, "page_a": str(page_a), "page_b": str(page_b), "predicted_boundary_label": str(value)}


class Stage10BTests(unittest.TestCase):
    def test_prompt_has_three_explicit_decision_criteria(self) -> None:
        prompt = build_judge_prompt_stage10b("consistent visible text")
        self.assertIn("PASS:", prompt)
        self.assertIn("REVIEW_REQUIRED:", prompt)
        self.assertIn("VALIDATION_INCONCLUSIVE:", prompt)

    def test_disagreement_is_associated_only_with_touching_visit(self) -> None:
        agreement_rows = {
            "xgboost": [row("d", 1, 2, 1), row("d", 2, 3, 0), row("d", 3, 4, 1)],
            "cross_encoder": [row("d", 1, 2, 0), row("d", 2, 3, 0), row("d", 3, 4, 1)],
            "openai": [row("d", 1, 2, 0), row("d", 2, 3, 0), row("d", 3, 4, 1)],
            "ensemble": [row("d", 1, 2, 0), row("d", 2, 3, 0), row("d", 3, 4, 1)],
        }
        _, agreement = _ensemble_and_agreement(agreement_rows)
        context = disagreement_context_for_visit(agreement, "d", VisitSegment("d", 1, 2), {("d", 1, 2): 0, ("d", 2, 3): 0, ("d", 3, 4): 1})
        self.assertEqual([(x["page_a"], x["page_b"]) for x in context], [(1, 2), (2, 3)])
        self.assertEqual(context[0]["predictions"], {"xgboost": 1, "cross_encoder": 0, "openai": 0})
        self.assertNotIn("actual_boundary_label", json.dumps(context))

    def test_all_agreement_is_explicitly_payloaded(self) -> None:
        agreement_rows = {model: [row("d", 1, 2, 0)] for model in ("xgboost", "cross_encoder", "openai")}
        agreement_rows["ensemble"] = [row("d", 1, 2, 0)]
        _, agreement = _ensemble_and_agreement(agreement_rows)
        context = disagreement_context_for_visit(agreement, "d", VisitSegment("d", 1, 2), {("d", 1, 2): 0})
        self.assertEqual(context[0]["agreement_type"], "all_models_agree")
        self.assertTrue(context[0]["all_models_agree"])

    def test_prompt_includes_disagreement_fields_without_ground_truth(self) -> None:
        prompt = build_judge_prompt_stage10b("text", disagreement_evidence=[{"page_a": 1, "page_b": 2, "predictions": {"xgboost": 1, "cross_encoder": 0, "openai": 0}, "majority_ensemble": 0, "all_models_agree": False, "agreement_type": "two_to_one"}])
        self.assertIn("majority_ensemble", prompt)
        self.assertNotIn("actual_boundary_label", prompt)

    def test_clear_consistent_evidence_can_pass(self) -> None:
        judge = {"validation_status": "PASS", "human_review_required": False}
        self.assertEqual(combine_decision([], judge)["status"], "PASS")

    def test_concrete_merge_or_structure_concern_requires_review(self) -> None:
        judge = {"validation_status": "REVIEW_REQUIRED", "human_review_required": True}
        self.assertEqual(combine_decision([], judge)["status"], "REVIEW_REQUIRED")

    def test_insufficient_evidence_is_inconclusive(self) -> None:
        judge = {"validation_status": "VALIDATION_INCONCLUSIVE", "human_review_required": True}
        self.assertEqual(combine_decision([], judge)["status"], "VALIDATION_INCONCLUSIVE")

    def test_malformed_judge_response_is_safe_inconclusive(self) -> None:
        client = Mock()
        client.chat.return_value = {"message": {"content": "not-json"}}
        result = safe_judge_visit_stage10b(client, "synthetic visible text")
        self.assertEqual(result["validation_status"], "VALIDATION_INCONCLUSIVE")
        self.assertFalse(result["response_valid"])

    def test_ollama_failure_is_safe_inconclusive(self) -> None:
        client = Mock()
        client.chat.side_effect = urllib.error.URLError("offline")
        result = safe_judge_visit_stage10b(client, "synthetic visible text")
        self.assertEqual(result["validation_status"], "VALIDATION_INCONCLUSIVE")
        self.assertEqual(result["supporting_evidence"], ["ollama_unavailable_or_timeout"])

    def test_sanitization_excludes_identity_and_ground_truth_fields(self) -> None:
        prompt = build_judge_prompt_stage10b(sanitize_page_text(
            "Patient Name: Redacted\nMRN: 123\nDOB: 01/01/1980\nEncounter ID: X\nVisible clinical note"
        ))
        self.assertIn("Visible clinical note", prompt)
        self.assertNotIn("Redacted", prompt)
        self.assertNotIn("123", prompt)
        self.assertNotIn("actual_boundary_label", prompt)

    def test_judge_prompt_contains_no_ground_truth_in_disagreement_payload(self) -> None:
        prompt = build_judge_prompt_stage10b(
            "synthetic visit",
            disagreement_evidence=[{
                "page_a": 2, "page_b": 3,
                "predictions": {"xgboost": 1, "cross_encoder": 0, "openai": 1},
                "majority_ensemble": 1,
                "all_models_agree": False,
                "agreement_type": "two_to_one_disagreement",
            }],
        )
        self.assertNotIn("actual_boundary_label", prompt)


if __name__ == "__main__":
    unittest.main()
