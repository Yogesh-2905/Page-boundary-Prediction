"""Run isolated Stage 15 Qwen validation on the existing Stage 10B visits."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.cross_encoder_boundary import load_page_text  # noqa: E402
from src.validation.llm_judge import OLLAMA_MODEL, create_client  # noqa: E402
from src.validation.llm_judge_stage14 import safe_judge_visit_stage14  # noqa: E402
from src.validation.validation_pipeline import sanitize_page_text  # noqa: E402


def main() -> int:
    stage10b_path = PROJECT_ROOT / "artifacts" / "reports" / "stage10b_local_validation_results.json"
    page_text_path = PROJECT_ROOT / "data" / "processed" / "page_text.jsonl"
    output_path = PROJECT_ROOT / "artifacts" / "reports" / "stage15_validation_results.json"
    stage10b = json.loads(stage10b_path.read_text(encoding="utf-8"))
    visits = stage10b["visits"]
    if len(visits) != 18 or stage10b.get("model") != OLLAMA_MODEL:
        raise ValueError("Stage 10B input does not contain the expected 18 Qwen visits")

    pages = {key: sanitize_page_text(text) for key, text in load_page_text(page_text_path).items()}
    client = create_client()
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    results: list[dict[str, object]] = []
    for index, visit in enumerate(visits):
        document_id = visit["document_id"]
        start_page = int(visit["start_page"])
        end_page = int(visit["end_page"])
        visit_text = "\n\n".join(
            pages.get((document_id, page), "") for page in range(start_page, end_page + 1)
        )
        same_document = [item for item in visits if item["document_id"] == document_id]
        visit_index = same_document.index(visit)
        adjacent: list[str] = []
        if visit_index > 0:
            adjacent.append(pages.get((document_id, int(same_document[visit_index - 1]["end_page"])), ""))
        if visit_index + 1 < len(same_document):
            adjacent.append(pages.get((document_id, int(same_document[visit_index + 1]["start_page"])), ""))
        stage14 = safe_judge_visit_stage14(
            client,
            visit_text,
            adjacent,
            visit.get("model_disagreement_evidence", []),
        )
        original_evidence = next(item for item in visit["evidence"] if item["source"] == "llm_judge")
        results.append({
            "visit_index": index + 1,
            "document_id": document_id,
            "start_page": start_page,
            "end_page": end_page,
            "model_disagreement_evidence": visit.get("model_disagreement_evidence", []),
            "original_stage10b": {
                "validation_status": visit["status"],
                "risk_level": original_evidence["risk_level"],
                "suspected_issue": original_evidence["suspected_issue"],
                "explanation": original_evidence["explanation"],
            },
            "stage14": stage14,
        })
    finished_at = datetime.now(timezone.utc).isoformat()
    output = {
        "stage": "15",
        "provider": "Ollama",
        "model": OLLAMA_MODEL,
        "split": stage10b.get("split"),
        "visit_count": len(results),
        "run_started_utc": started_at,
        "run_finished_utc": finished_at,
        "total_execution_seconds": time.perf_counter() - started,
        "ground_truth_loaded": False,
        "results": results,
    }
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "visits": len(results), "model": OLLAMA_MODEL}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
