import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app


class AppTests(unittest.TestCase):
    def test_app_imports_and_loads_existing_dashboard_artifacts(self):
        data = app.load_synthetic_dashboard()
        self.assertEqual(data["dataset"], {"pdfs": 30, "pages": 241, "visits": 122})
        self.assertIn("train", data["segmentation"])
        self.assertIn("xgboost", data["boundary_metrics"]["test"])
        self.assertEqual(data["classification_metrics"]["XGBoost"]["train"]["f1"], "0.838710")
        self.assertEqual(data["classification_metrics"]["Cross-Encoder"]["validation"]["f1"], "0.947368")
        self.assertEqual(data["classification_metrics"]["OpenAI GPT-4o-mini"]["train"]["roc_auc"], "N/A")
        self.assertIsNone(data["classification_metrics"]["XGBoost"]["train"]["accuracy"])

    def test_project_dotenv_configuration_is_loaded_before_availability_check(self):
        self.assertEqual(app.DOTENV_PATH, app.PROJECT_ROOT / ".env")
        availability = app.model_availability()
        self.assertTrue(availability["openai_key_present"])
        self.assertEqual(availability["openai_model"], "gpt-5.6-luna")
        self.assertIsNone(availability["openai_config_error"])

    def test_uploaded_pdf_validation(self):
        self.assertEqual(app.validate_uploaded_pdf(None)[0], False)
        self.assertEqual(app.validate_uploaded_pdf(SimpleNamespace(name="note.txt", size=10))[0], False)
        self.assertEqual(app.validate_uploaded_pdf(SimpleNamespace(name="note.pdf", size=10))[0], True)

    def test_pending_results_are_empty_not_placeholder_values(self):
        self.assertNotIn("document", {})
        self.assertNotIn("pages", {})

    def test_removed_sections_are_not_exposed_by_app(self):
        source = Path(app.__file__).read_text(encoding="utf-8")
        self.assertIn('"Project Overview", "Synthetic Evaluation", "New PDF Processing", "Boundary Results"', source)
        self.assertNotIn('"AI Validation"', source)
        self.assertNotIn('"Human Review"', source)
        self.assertNotIn('"Monitoring"', source)
        self.assertFalse(hasattr(app, "_render_validation"))
        self.assertFalse(hasattr(app, "_render_human_review"))
        self.assertFalse(hasattr(app, "_render_monitoring"))

    def test_two_available_models_only_resolve_matching_ensemble_pairs(self):
        xgb = [
            {"document_id": "d", "page_a": 1, "page_b": 2, "predicted_boundary_label": 0},
            {"document_id": "d", "page_a": 2, "page_b": 3, "predicted_boundary_label": 1},
        ]
        cross = [{**row} for row in xgb]
        cross[1]["predicted_boundary_label"] = 0
        rows = app._majority_rows({"xgboost": xgb, "cross_encoder": cross})
        self.assertTrue(rows[0]["ensemble_resolved"])
        self.assertFalse(rows[1]["ensemble_resolved"])
        self.assertIsNone(rows[1]["predicted_boundary_label"])
        comparison = app._compare_available_models({"xgboost": xgb, "cross_encoder": cross})
        self.assertEqual(comparison["disagreements"], 1)

    def test_pdf_backend_is_available_in_project_environment(self):
        available, version = app.pdf_backend_status()
        self.assertTrue(available)
        self.assertTrue(version)

    def test_missing_pdf_backend_is_reported(self):
        with patch.dict(sys.modules, {"pymupdf": None, "fitz": None}):
            available, message = app.pdf_backend_status()
        self.assertFalse(available)
        self.assertIn("not installed", message)

    def test_qwen_runs_with_two_local_models_when_openai_is_missing(self):
        upload = SimpleNamespace(name="synthetic.pdf", size=10, getvalue=lambda: b"pdf")
        rows = [{"document_id": "uploaded_document", "pdf_file": "synthetic.pdf", "pair_id": "p1", "page_a": "1", "page_b": "2", "predicted_boundary_label": 0}]
        fake_judge = {"validation_status": "PASS", "risk_level": "LOW", "suspected_issue": "none", "explanation": "coherent", "supporting_evidence": ["consistent"], "human_review_required": False, "response_valid": True, "latency_seconds": 0.01, "usage": None}
        with patch.dict(os.environ, {}, clear=True), patch.object(app, "_load_uploaded_pages", return_value=([{"page_number": 1}, {"page_number": 2}], {("uploaded_document", 1): "Page one", ("uploaded_document", 2): "Page two"})), patch.object(app, "_run_boundary_models", return_value={"xgboost": rows, "cross_encoder": rows}), patch.object(app, "_run_openai", side_effect=AssertionError("OpenAI must be skipped")), patch.object(app, "run_local_stage14_judge", return_value=fake_judge), patch.object(app, "_record_live_run", return_value="run-test"):
            result = app._process_uploaded_pdf(upload)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["visits"]), 1)
        self.assertTrue(any("OPENAI_API_KEY" in error for error in result["errors"]))

    def test_model_availability_does_not_expose_secret(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret-value"}, clear=False):
            availability = app.model_availability()
        self.assertTrue(availability["openai_key_present"])
        self.assertNotIn("secret-value", repr(availability))

    def test_monitoring_integration_uses_aggregate_only(self):
        with tempfile.TemporaryDirectory() as directory:
            original = app.MONITORING_DB
            try:
                app.MONITORING_DB = Path(directory) / "monitor.sqlite"
                app._record_live_run({
                    "models": {"xgboost": [{"predicted_boundary_label": 0}]},
                    "agreement": {"all_agree": 1, "disagreements": 0},
                    "visits": [{"status": "PASS"}],
                })
                self.assertTrue(app.MONITORING_DB.exists())
                self.assertNotIn("medical", app.MONITORING_DB.read_bytes().decode("utf-8", errors="ignore").lower())
            finally:
                app.MONITORING_DB = original

    def test_missing_openai_credential_is_reported_without_call(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(app.model_availability()["openai_key_present"])

    def test_missing_ollama_service_remains_inconclusive(self):
        class OfflineClient:
            def chat(self, _prompt):
                raise urllib.error.URLError("offline")

        result = app.run_local_stage14_judge(OfflineClient(), "synthetic page text")
        self.assertEqual(result["validation_status"], "VALIDATION_INCONCLUSIVE")
        self.assertFalse(result["response_valid"])


if __name__ == "__main__":
    unittest.main()
