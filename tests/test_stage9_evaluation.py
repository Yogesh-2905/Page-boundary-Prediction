"""Stage 9 ensemble and alignment tests; API calls are not made here."""

from __future__ import annotations

import unittest
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

from src.evaluation.stage9_evaluation import build_ensemble_rows, write_rows
from src.models.openai_boundary_baseline import PairExample, Prediction
import scripts.evaluate_stage9 as stage9_runner


def row(pair_id: str, page_a: int, page_b: int, label: int, prediction: int) -> dict[str, str]:
    return {
        "document_id": "document_027",
        "pdf_file": "patient_27_Hayashi.pdf",
        "pair_id": pair_id,
        "page_a": str(page_a),
        "page_b": str(page_b),
        "actual_boundary_label": str(label),
        "predicted_boundary_label": str(prediction),
    }


class Stage9EvaluationTests(unittest.TestCase):
    def _reference_rows(self) -> list[dict[str, str]]:
        return [row("p1", 1, 2, 0, 0), row("p2", 2, 3, 1, 0)]

    def _prediction_rows(self, prediction: int = 0) -> list[dict[str, object]]:
        return [dict(item, predicted_boundary_label=prediction) for item in self._reference_rows()]

    def test_majority_voting_is_exactly_two_of_three(self) -> None:
        reference = [row("p1", 1, 2, 0, 0), row("p2", 2, 3, 1, 0)]
        model_rows = {
            "xgboost": [row("p1", 1, 2, 0, 1), row("p2", 2, 3, 1, 0)],
            "cross_encoder": [row("p1", 1, 2, 0, 1), row("p2", 2, 3, 1, 1)],
            "openai": [row("p1", 1, 2, 0, 0), row("p2", 2, 3, 1, 1)],
        }
        ensemble, agreement = build_ensemble_rows(reference, model_rows)
        self.assertEqual([item["predicted_boundary_label"] for item in ensemble], [1, 1])
        self.assertEqual(agreement["all_models_agree"], 0)
        self.assertEqual(agreement["models_disagree"], 2)
        self.assertEqual(agreement["vote_patterns"], {"011": 1, "110": 1})

    def test_all_model_agreement_is_reported(self) -> None:
        reference = [row("p1", 1, 2, 0, 0)]
        model_rows = {model: [row("p1", 1, 2, 0, 0)] for model in ("xgboost", "cross_encoder", "openai")}
        _, agreement = build_ensemble_rows(reference, model_rows)
        self.assertEqual(agreement["all_models_agree"], 1)
        self.assertEqual(agreement["models_disagree"], 0)
        self.assertEqual(agreement["agreement_rate"], 1.0)

    def test_prediction_alignment_rejects_missing_or_unexpected_pairs(self) -> None:
        reference = [row("p1", 1, 2, 0, 0)]
        valid = [row("p1", 1, 2, 0, 0)]
        missing = [row("p2", 2, 3, 0, 0)]
        model_rows = {"xgboost": valid, "cross_encoder": valid, "openai": missing}
        with self.assertRaises(ValueError):
            build_ensemble_rows(reference, model_rows)

    def test_test_split_is_not_used_by_unit_test_inputs(self) -> None:
        self.assertEqual("document_027", row("p1", 1, 2, 0, 0)["document_id"])

    def test_generate_openai_uses_cross_encoder_page_loader_and_handles_failure(self) -> None:
        example = PairExample("document_027", "patient_27_Hayashi.pdf", "p1", 1, 2, "Page A", "Page B", 0)
        valid_prediction = Prediction(0, 0.95, "continuation", 0.01, True, None, {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
        failed_prediction = Prediction(None, None, "Prediction unavailable", 0.01, False, "authentication", {"input_tokens": None, "output_tokens": None, "total_tokens": None})
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "test_features.csv"
            output_path = Path(directory) / "openai_test_predictions.csv"
            with input_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["document_id", "pdf_file", "pair_id", "page_a", "page_b", "actual_boundary_label"])
                writer.writeheader()
                writer.writerow({"document_id": "document_027", "pdf_file": "patient_27_Hayashi.pdf", "pair_id": "p1", "page_a": 1, "page_b": 2, "actual_boundary_label": 0})
            with patch.object(stage9_runner, "load_cross_page_text", return_value={("document_027", 1): "Page A", ("document_027", 2): "Page B"}) as loader:
                with patch.object(stage9_runner, "build_cross_examples", return_value=[example]) as build_examples:
                    with patch.object(stage9_runner, "predict_examples", return_value=[valid_prediction]):
                        result = stage9_runner._generate_openai(input_path, output_path, object())
            loader.assert_called_once()
            build_examples.assert_called_once()
            self.assertEqual(result["rows"], 1)
            self.assertTrue(output_path.exists())
            with output_path.open(encoding="utf-8", newline="") as handle:
                self.assertEqual(next(csv.DictReader(handle))["response_valid"], "True")

            failed_output_path = Path(directory) / "openai_failed_predictions.csv"
            with patch.object(stage9_runner, "load_cross_page_text", return_value={}):
                with patch.object(stage9_runner, "build_cross_examples", return_value=[example]):
                    with patch.object(stage9_runner, "predict_examples", return_value=[failed_prediction]):
                        stage9_runner._generate_openai(input_path, failed_output_path, object())
            with failed_output_path.open(encoding="utf-8", newline="") as handle:
                failed_row = next(csv.DictReader(handle))
            self.assertEqual(failed_row["response_valid"], "False")
            self.assertEqual(failed_row["error_category"], "authentication")

    def test_valid_local_predictions_are_reused_and_missing_openai_is_generated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {model: root / f"{model}.csv" for model in ("xgboost", "cross_encoder", "openai")}
            write_rows(paths["xgboost"], self._prediction_rows())
            write_rows(paths["cross_encoder"], self._prediction_rows())
            openai_rows = self._prediction_rows(1)
            with patch.object(stage9_runner, "_generate_xgboost", side_effect=AssertionError("XGBoost rerun")):
                with patch.object(stage9_runner, "_generate_cross_encoder", side_effect=AssertionError("Cross-Encoder rerun")):
                    with patch.object(stage9_runner, "create_client", return_value=object()) as create_client:
                        with patch.object(stage9_runner, "_minimal_openai_check", return_value={"status": "ok"}):
                            with patch.object(stage9_runner, "_generate_openai") as generate_openai:
                                def generate(*args: object, **kwargs: object) -> dict[str, object]:
                                    write_rows(paths["openai"], openai_rows)
                                    return {"rows": len(openai_rows)}
                                generate_openai.side_effect = generate
                                validation, _, inference = stage9_runner._ensure_test_predictions(
                                    root / "test_features.csv", self._reference_rows(), paths
                                )
            create_client.assert_called_once()
            generate_openai.assert_called_once()
            self.assertFalse(inference["openai"]["reused"])
            self.assertTrue(validation["xgboost"]["valid"])
            self.assertTrue(validation["cross_encoder"]["valid"])
            self.assertTrue(validation["openai_after_generation"]["valid"])

    def test_invalid_existing_local_prediction_stops_before_openai(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {model: root / f"{model}.csv" for model in ("xgboost", "cross_encoder", "openai")}
            write_rows(paths["xgboost"], self._prediction_rows()[:1])
            write_rows(paths["cross_encoder"], self._prediction_rows())
            with patch.object(stage9_runner, "create_client") as create_client:
                with self.assertRaises(RuntimeError):
                    stage9_runner._ensure_test_predictions(root / "test_features.csv", self._reference_rows(), paths)
            create_client.assert_not_called()

    def test_ensemble_is_blocked_when_any_prediction_file_is_incomplete(self) -> None:
        reference = self._reference_rows()
        valid = self._prediction_rows()
        with self.assertRaises(ValueError):
            build_ensemble_rows(reference, {"xgboost": valid, "cross_encoder": valid, "openai": valid[:1]})


if __name__ == "__main__":
    unittest.main()
