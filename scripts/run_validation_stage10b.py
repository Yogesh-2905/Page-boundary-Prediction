"""Run the isolated Stage 10B local Qwen validation experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.cross_encoder_boundary import load_page_text  # noqa: E402
from src.validation.llm_judge import OLLAMA_MODEL, create_client  # noqa: E402
from src.validation.llm_judge_stage10b import safe_judge_visit_stage10b  # noqa: E402
from src.validation.validation_pipeline import load_split_model_rows, sanitize_page_text  # noqa: E402
from src.validation.validation_pipeline_stage10b import validate_split_stage10b  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.error("Use --run to execute Stage 10B validation.")
    pages = {key: sanitize_page_text(text) for key, text in load_page_text(PROJECT_ROOT / "data" / "processed" / "page_text.jsonl").items()}
    reference, model_rows = load_split_model_rows(PROJECT_ROOT, "test")
    client = create_client()
    result = validate_split_stage10b(
        reference,
        model_rows,
        pages,
        judge=lambda text, adjacent, disagreement: safe_judge_visit_stage10b(client, text, adjacent, disagreement),
    )
    result["provider"] = "Ollama"
    result["model"] = OLLAMA_MODEL
    result["split"] = "test"
    result["documents"] = sorted({visit["document_id"] for visit in result["visits"]})
    result["ground_truth_loaded"] = False
    output = PROJECT_ROOT / "artifacts" / "reports" / "stage10b_local_validation_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    visits = result["visits"]
    judge_items = [item for visit in visits for item in visit["evidence"] if item.get("source") == "llm_judge"]
    latencies = [item["latency_seconds"] for item in judge_items if isinstance(item.get("latency_seconds"), (int, float))]
    usages = [item["usage"] for item in judge_items if isinstance(item.get("usage"), dict)]
    report = [
        "# Stage 10B Local Qwen Validation", "", "- Provider: Ollama", f"- Model: {OLLAMA_MODEL}", "- Split: test", "- Ground truth loaded: no", "",
        "| Visits | PASS | REVIEW_REQUIRED | VALIDATION_INCONCLUSIVE | Human review | Agreements | Disagreements | Ensemble verified |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| {len(visits)} | {sum(v['status']=='PASS' for v in visits)} | {sum(v['status']=='REVIEW_REQUIRED' for v in visits)} | {sum(v['status']=='VALIDATION_INCONCLUSIVE' for v in visits)} | {sum(v['human_review_required'] for v in visits)} | {result['agreement']['all_agree']} | {result['agreement']['disagreements']} | {result['agreement']['ensemble_verified']} |",
        "", "## Judge execution", "", f"- Successful structured responses: {sum(item.get('response_valid') is True for item in judge_items)}", f"- Failed or inconclusive responses: {sum(item.get('response_valid') is not True for item in judge_items)}", f"- Total latency seconds: {sum(latencies):.3f}", f"- Average latency seconds: {sum(latencies)/len(latencies):.3f}" if latencies else "- Average latency seconds: N/A", f"- Usage: {json.dumps({field: sum(item.get(field) or 0 for item in usages) for field in ('input_tokens','output_tokens','total_tokens')}) if usages else 'N/A'}", "", "## Limitations", "", "- This experiment is a validation aid and does not establish accuracy, error catch rate, false-flag rate, or Cohen's kappa.", "- Human review is required for any REVIEW_REQUIRED or VALIDATION_INCONCLUSIVE result.", "",
    ]
    for visit in visits:
        judge = next((item for item in visit["evidence"] if item.get("source") == "llm_judge"), {})
        report.append(f"- {visit['document_id']} pages {visit['start_page']}-{visit['end_page']}: {visit['status']} — {judge.get('explanation', 'No judge result')}")
    (PROJECT_ROOT / "reports" / "stage10b_local_validation_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"output": str(output), "visits": len(visits), "model": OLLAMA_MODEL}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
