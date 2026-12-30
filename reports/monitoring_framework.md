# Monitoring Framework

## Purpose

Stage 16 adds a reusable, Streamlit-independent monitoring store. It records aggregate run information and human feedback without storing raw medical text, PDFs, patient identifiers, credentials, or API keys.

## Storage

[`src/monitoring/monitor_store.py`](../src/monitoring/monitor_store.py) uses append-only SQLite tables for processing runs and human feedback. Public operations include:

- `record_run`
- `record_human_feedback`
- `get_run`
- `list_runs`
- `trend_data`
- `list_human_feedback`
- `summary`

Run records include run ID, UTC timestamp, run type, document/visit counts, model and validator versions, aggregate boundary counts, agreement/disagreement counts, validator decision distributions, latency, token totals, human-review summaries, and metric objects.

Synthetic evaluation and live PDF processing are separate run types. Human feedback is stored separately so agreement labels are not silently reused as independent issue truth.

## Metric boundaries

The framework keeps three categories separate:

1. Boundary prediction performance.
2. Validator diagnostic performance.
3. Human-AI agreement.

Unavailable metrics are stored as N/A objects with an explanation rather than as zero. Validator error catch rate, recall, false flag rate, and diagnostic accuracy require independent issue labels. `JUSTIFIED` and `NOT_JUSTIFIED` agreement labels are not sufficient.

## Privacy controls

The store rejects prohibited raw-text and credential-shaped payload fields. It does not accept or persist page text, PDF content, patient names, MRNs, DOBs, API keys, or authorization headers. Live extracted text remains session-local to the Streamlit workflow.

## Current status

The store is ready for future Streamlit integration and supports historical trend retrieval. The monitoring-error target of at most three percentage points is unverified: one reviewed batch cannot establish longitudinal monitoring error. Repeated independently reviewed batches with valid reference measurements are required.

## Tests and usage

Focused monitoring tests cover append/retrieval, duplicate protection, run-type filtering, human feedback, N/A metrics, synthetic/live separation, trend retrieval, and rejection of raw-text/PHI-shaped payloads. The application records live aggregate runs through the same API rather than duplicating storage logic.
