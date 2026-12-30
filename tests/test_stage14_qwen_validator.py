"""Synthetic mocked tests for the isolated Stage 14 Qwen judge."""

from __future__ import annotations

import json
import unittest
import urllib.error
from unittest.mock import Mock

from src.validation.llm_judge_stage14 import (
    apply_stage14_decision_policy,
    build_judge_prompt_stage14,
    safe_judge_visit_stage14,
)


def response(status: str, issue: str, evidence: list[str]) -> dict[str, object]:
    payload = {
        "validation_status": status,
        "risk_level": "LOW" if status == "PASS" else "MEDIUM",
        "suspected_issue": issue,
        "explanation": evidence[0],
        "supporting_evidence": evidence,
        "human_review_required": status != "PASS",
    }
    return {"message": {"content": json.dumps(payload)}}


class Stage14QwenTests(unittest.TestCase):
    def test_repeated_sections_without_structural_error_can_pass(self) -> None:
        prompt = build_judge_prompt_stage14("Synthetic note with repeated template headings; same encounter continues.")
        self.assertIn("Repetition alone is not evidence", prompt)
        self.assertIn("PASS:", prompt)

    def test_repeated_sections_with_contradiction_can_require_review(self) -> None:
        client = Mock()
        client.chat.return_value = response("REVIEW_REQUIRED", "structural_inconsistency", ["Different encounter dates occur inside the reconstructed visit."])
        result = safe_judge_visit_stage14(client, "Synthetic pages with contradictory encounter dates.")
        self.assertEqual(result["validation_status"], "REVIEW_REQUIRED")
        self.assertTrue(result["human_review_required"])

    def test_provider_date_variation_alone_is_not_a_required_review(self) -> None:
        prompt = build_judge_prompt_stage14("Provider A and provider B appear in adjacent context.", ("Adjacent page has another provider and date.",))
        self.assertIn("not an internal contradiction", prompt)
        client = Mock()
        client.chat.return_value = response("PASS", "none", ["The current visit pages remain coherent."])
        result = safe_judge_visit_stage14(client, "Current visit is coherent.", ("Adjacent page has another provider and date.",))
        self.assertEqual(result["validation_status"], "PASS")

    def test_model_disagreement_without_content_problem_can_pass(self) -> None:
        prompt = build_judge_prompt_stage14("Coherent synthetic visit.", disagreement_evidence=[{"agreement_type": "two_to_one_disagreement"}])
        self.assertIn("not proof of a wrong boundary", prompt)
        client = Mock()
        client.chat.return_value = response("PASS", "none", ["No concrete page-content problem is shown."])
        self.assertEqual(safe_judge_visit_stage14(client, "Coherent synthetic visit.", disagreement_evidence=[])["validation_status"], "PASS")

    def test_genuine_merge_evidence_can_require_review(self) -> None:
        client = Mock()
        client.chat.return_value = response("REVIEW_REQUIRED", "possible_merge", ["Two incompatible encounter headers occur within the visit."])
        result = safe_judge_visit_stage14(client, "Pages contain incompatible encounter headers.")
        self.assertEqual(result["validation_status"], "REVIEW_REQUIRED")

    def test_insufficient_evidence_is_inconclusive(self) -> None:
        client = Mock()
        client.chat.return_value = response("VALIDATION_INCONCLUSIVE", "missing_or_ambiguous_information", ["The supplied page text is incomplete."])
        result = safe_judge_visit_stage14(client, "")
        self.assertEqual(result["validation_status"], "VALIDATION_INCONCLUSIVE")
        self.assertTrue(result["human_review_required"])

    def test_review_decision_requires_evidence(self) -> None:
        with self.assertRaises(ValueError):
            apply_stage14_decision_policy({
                "validation_status": "REVIEW_REQUIRED",
                "supporting_evidence": [],
                "human_review_required": True,
            })

    def test_ollama_failure_is_safe_inconclusive(self) -> None:
        client = Mock()
        client.chat.side_effect = urllib.error.URLError("offline")
        result = safe_judge_visit_stage14(client, "synthetic text")
        self.assertEqual(result["validation_status"], "VALIDATION_INCONCLUSIVE")
        self.assertFalse(result["response_valid"])

    def test_prompt_excludes_ground_truth_and_identity_inputs(self) -> None:
        prompt = build_judge_prompt_stage14("Visible synthetic clinical text only.")
        self.assertNotIn("actual_boundary_label", prompt)
        self.assertIn("Do not use hidden labels", prompt)
        self.assertNotIn("Patient Name: Alice", prompt)


if __name__ == "__main__":
    unittest.main()
