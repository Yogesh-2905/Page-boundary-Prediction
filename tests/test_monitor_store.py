from pathlib import Path

import pytest

from src.monitoring import MonitoringStore, na_metric


def _run(store: MonitoringStore, run_id: str, run_type: str = "synthetic_evaluation") -> None:
    store.record_run(
        run_id=run_id,
        timestamp_utc=f"2026-01-0{len(run_id)}T00:00:00+00:00",
        run_type=run_type,
        document_count=2,
        visit_count=3,
        model_version="xgb-1;cross-encoder-1",
        validator_version="qwen3:4b-stage14",
        boundary_summary={
            "models": {"xgboost": {"prediction_count": 4, "predicted_boundary_count": 1}},
            "agreement_count": 3,
            "disagreement_count": 1,
        },
        validator_summary={"PASS": 2, "REVIEW_REQUIRED": 1, "INCONCLUSIVE": 0},
        human_summary={"reviewed_visit_count": 0, "agreement_metrics_available": False},
        metrics={
            "boundary_prediction": {"f1": na_metric("No reference labels recorded")},
            "validator_diagnostic": {"error_catch_rate": na_metric("No independent issue labels")},
            "human_ai_agreement": {"agreement_rate": na_metric("No feedback yet")},
        },
    )


def test_record_and_retrieve_run(tmp_path: Path) -> None:
    with MonitoringStore(tmp_path / "monitor.sqlite") as store:
        _run(store, "run1")
        result = store.get_run("run1")
        assert result is not None
        assert result["document_count"] == 2
        assert result["boundary_summary"]["disagreement_count"] == 1
        assert result["metrics"]["validator_diagnostic"]["error_catch_rate"]["status"] == "N/A"


def test_append_filter_and_duplicate_does_not_overwrite(tmp_path: Path) -> None:
    with MonitoringStore(tmp_path / "monitor.sqlite") as store:
        _run(store, "run1")
        _run(store, "run2", "live_pdf_processing")
        assert len(store.list_runs()) == 2
        assert len(store.list_runs(run_type="live_pdf_processing")) == 1
        with pytest.raises(Exception):
            _run(store, "run1")
        assert len(store.list_runs()) == 2


def test_human_feedback_is_recorded_without_recasting_agreement(tmp_path: Path) -> None:
    with MonitoringStore(tmp_path / "monitor.sqlite") as store:
        _run(store, "run1")
        feedback_id = store.record_human_feedback(
            run_id="run1", reviewed_visit_count=3, confirmed_issue_count=0,
            confirmed_no_issue_count=2, uncertain_count=1,
            boundary_correction_count=0, justified_count=2, not_justified_count=1,
        )
        assert feedback_id > 0
        row = store.list_human_feedback("run1")[0]
        assert row["justified_count"] == 2
        assert store.summary()["human_feedback_totals"]["confirmed_issue_count"] == 0
        assert "diagnostic metrics require independent labels" in store.summary()["note"]


def test_synthetic_and_live_records_remain_distinguishable(tmp_path: Path) -> None:
    with MonitoringStore(tmp_path / "monitor.sqlite") as store:
        _run(store, "run1")
        _run(store, "run2", "live_pdf_processing")
        assert store.summary()["runs_by_type"] == {"live_pdf_processing": 1, "synthetic_evaluation": 1}
        assert len(store.trend_data(run_type="synthetic_evaluation")) == 1


def test_raw_text_and_phi_shaped_payloads_are_rejected(tmp_path: Path) -> None:
    with MonitoringStore(tmp_path / "monitor.sqlite") as store:
        with pytest.raises(ValueError, match="prohibited"):
            store.record_run(
                run_id="unsafe", run_type="live_pdf_processing", document_count=1,
                visit_count=1, model_version="m", validator_version="v",
                boundary_summary={"raw_text": "RAW MEDICAL TEXT"},
                validator_summary={}, human_summary={}, metrics={},
            )
        assert store.list_runs() == []


def test_na_metric_requires_reason() -> None:
    assert na_metric("not applicable") == {
        "value": None, "status": "N/A", "reason": "not applicable"
    }
    with pytest.raises(ValueError):
        na_metric(" ")
