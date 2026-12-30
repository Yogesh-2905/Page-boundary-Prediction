"""SQLite-backed aggregate monitoring for Stage 16.

The store deliberately accepts run summaries rather than page-level records or
medical text.  Human ``justified`` counts are retained as agreement feedback;
they are never converted into independent diagnostic labels.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


RUN_TYPES = {"synthetic_evaluation", "live_pdf_processing"}
FORBIDDEN_KEYS = {
    "api_key", "authorization", "credential", "dob", "encounter_id",
    "medical_text", "mrn", "page_text", "password", "patient_name",
    "pdf", "pdf_path", "raw_text", "secret",
}


def na_metric(reason: str) -> dict[str, Any]:
    """Return the canonical representation for a metric that is unavailable."""
    if not reason.strip():
        raise ValueError("An N/A metric requires an explanation")
    return {"value": None, "status": "N/A", "reason": reason}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _contains_forbidden_key(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = re.sub(r"[^a-z0-9_]", "_", str(key).lower())
            if normalized in FORBIDDEN_KEYS:
                return str(key)
            found = _contains_forbidden_key(child)
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = _contains_forbidden_key(child)
            if found:
                return found
    return None


def _json_payload(value: Mapping[str, Any], field_name: str) -> str:
    forbidden = _contains_forbidden_key(value)
    if forbidden:
        raise ValueError(f"{field_name} contains a prohibited raw/credential field")
    try:
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be JSON serializable") from exc


def _decode_json(value: str) -> dict[str, Any]:
    return json.loads(value)


def _nonnegative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


class MonitoringStore:
    """Append-only aggregate monitoring store suitable for Stage 17 callers."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.db_path)
        self._connection.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        self._connection.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                run_id TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                run_type TEXT NOT NULL CHECK (run_type IN ('synthetic_evaluation', 'live_pdf_processing')),
                document_count INTEGER NOT NULL,
                visit_count INTEGER NOT NULL,
                model_version TEXT NOT NULL,
                validator_version TEXT NOT NULL,
                boundary_summary_json TEXT NOT NULL,
                validator_summary_json TEXT NOT NULL,
                human_summary_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS human_feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES monitoring_runs(run_id),
                recorded_at_utc TEXT NOT NULL,
                reviewed_visit_count INTEGER NOT NULL,
                confirmed_issue_count INTEGER NOT NULL,
                confirmed_no_issue_count INTEGER NOT NULL,
                uncertain_count INTEGER NOT NULL,
                boundary_correction_count INTEGER NOT NULL,
                justified_count INTEGER,
                not_justified_count INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_monitoring_runs_type_time
                ON monitoring_runs(run_type, timestamp_utc);
            """
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "MonitoringStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record_run(
        self,
        *,
        run_id: str,
        run_type: str,
        document_count: int,
        visit_count: int,
        model_version: str,
        validator_version: str,
        boundary_summary: Mapping[str, Any],
        validator_summary: Mapping[str, Any],
        human_summary: Mapping[str, Any],
        metrics: Mapping[str, Any],
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        if not run_id.strip():
            raise ValueError("run_id is required")
        if run_type not in RUN_TYPES:
            raise ValueError(f"run_type must be one of {sorted(RUN_TYPES)}")
        document_count = _nonnegative_int(document_count, "document_count")
        visit_count = _nonnegative_int(visit_count, "visit_count")
        if not model_version.strip() or not validator_version.strip():
            raise ValueError("model_version and validator_version are required")
        timestamp_utc = timestamp_utc or _utc_now()
        payloads = {
            "boundary_summary": _json_payload(boundary_summary, "boundary_summary"),
            "validator_summary": _json_payload(validator_summary, "validator_summary"),
            "human_summary": _json_payload(human_summary, "human_summary"),
            "metrics": _json_payload(metrics, "metrics"),
        }
        self._connection.execute(
            """
            INSERT INTO monitoring_runs
            (run_id, timestamp_utc, run_type, document_count, visit_count,
             model_version, validator_version, boundary_summary_json,
             validator_summary_json, human_summary_json, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, timestamp_utc, run_type, document_count, visit_count,
             model_version, validator_version, payloads["boundary_summary"],
             payloads["validator_summary"], payloads["human_summary"],
             payloads["metrics"]),
        )
        self._connection.commit()
        return self.get_run(run_id)  # type: ignore[return-value]

    @staticmethod
    def _run_from_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        for json_field, public_field in (
            ("boundary_summary_json", "boundary_summary"),
            ("validator_summary_json", "validator_summary"),
            ("human_summary_json", "human_summary"),
            ("metrics_json", "metrics"),
        ):
            result[public_field] = _decode_json(result.pop(json_field))
        return result

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT * FROM monitoring_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return self._run_from_row(row) if row else None

    def list_runs(
        self,
        *,
        run_type: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[dict[str, Any]]:
        if run_type is not None and run_type not in RUN_TYPES:
            raise ValueError(f"run_type must be one of {sorted(RUN_TYPES)}")
        clauses: list[str] = []
        params: list[str] = []
        if run_type:
            clauses.append("run_type = ?")
            params.append(run_type)
        if start_time:
            clauses.append("timestamp_utc >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("timestamp_utc <= ?")
            params.append(end_time)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._connection.execute(
            f"SELECT * FROM monitoring_runs{where} ORDER BY timestamp_utc, run_id", params
        ).fetchall()
        return [self._run_from_row(row) for row in rows]

    def record_human_feedback(
        self,
        *,
        run_id: str,
        reviewed_visit_count: int,
        confirmed_issue_count: int,
        confirmed_no_issue_count: int,
        uncertain_count: int,
        boundary_correction_count: int,
        justified_count: int | None = None,
        not_justified_count: int | None = None,
        recorded_at_utc: str | None = None,
    ) -> int:
        if self.get_run(run_id) is None:
            raise ValueError(f"Unknown run_id: {run_id}")
        required = {
            "reviewed_visit_count": reviewed_visit_count,
            "confirmed_issue_count": confirmed_issue_count,
            "confirmed_no_issue_count": confirmed_no_issue_count,
            "uncertain_count": uncertain_count,
            "boundary_correction_count": boundary_correction_count,
        }
        for field_name, value in required.items():
            _nonnegative_int(value, field_name)
        for field_name, value in (("justified_count", justified_count), ("not_justified_count", not_justified_count)):
            if value is not None:
                _nonnegative_int(value, field_name)
        cursor = self._connection.execute(
            """
            INSERT INTO human_feedback
            (run_id, recorded_at_utc, reviewed_visit_count, confirmed_issue_count,
             confirmed_no_issue_count, uncertain_count, boundary_correction_count,
             justified_count, not_justified_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, recorded_at_utc or _utc_now(), reviewed_visit_count,
             confirmed_issue_count, confirmed_no_issue_count, uncertain_count,
             boundary_correction_count, justified_count, not_justified_count),
        )
        self._connection.commit()
        return int(cursor.lastrowid)

    def list_human_feedback(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id:
            rows = self._connection.execute(
                "SELECT * FROM human_feedback WHERE run_id = ? ORDER BY feedback_id", (run_id,)
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM human_feedback ORDER BY feedback_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def trend_data(self, *, run_type: str | None = None) -> list[dict[str, Any]]:
        return [
            {
                "run_id": run["run_id"],
                "timestamp_utc": run["timestamp_utc"],
                "run_type": run["run_type"],
                "document_count": run["document_count"],
                "visit_count": run["visit_count"],
                "boundary_summary": run["boundary_summary"],
                "validator_summary": run["validator_summary"],
                "metrics": run["metrics"],
            }
            for run in self.list_runs(run_type=run_type)
        ]

    def summary(self) -> dict[str, Any]:
        runs = self.list_runs()
        feedback = self.list_human_feedback()
        validator_totals = {"PASS": 0, "REVIEW_REQUIRED": 0, "INCONCLUSIVE": 0}
        totals = {"documents": 0, "visits": 0, "agreement": 0, "disagreement": 0}
        by_type: dict[str, int] = {run_type: 0 for run_type in sorted(RUN_TYPES)}
        for run in runs:
            by_type[run["run_type"]] += 1
            totals["documents"] += run["document_count"]
            totals["visits"] += run["visit_count"]
            boundary = run["boundary_summary"]
            totals["agreement"] += int(boundary.get("agreement_count", 0))
            totals["disagreement"] += int(boundary.get("disagreement_count", 0))
            for decision in validator_totals:
                validator_totals[decision] += int(run["validator_summary"].get(decision, 0))
        feedback_totals = {
            field: sum(int(row[field] or 0) for row in feedback)
            for field in (
                "reviewed_visit_count", "confirmed_issue_count", "confirmed_no_issue_count",
                "uncertain_count", "boundary_correction_count",
                "justified_count", "not_justified_count",
            )
        }
        return {
            "total_runs": len(runs),
            "total_documents": totals["documents"],
            "total_visits": totals["visits"],
            "runs_by_type": by_type,
            "boundary_agreement_totals": {
                "agreement_count": totals["agreement"],
                "disagreement_count": totals["disagreement"],
            },
            "validator_decision_totals": validator_totals,
            "human_feedback_totals": feedback_totals,
            "note": "Agreement feedback is not independent issue truth; diagnostic metrics require independent labels.",
        }
