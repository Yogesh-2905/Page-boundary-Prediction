"""Run Stage 10 independent validation; real judge calls require explicit --run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.cross_encoder_boundary import load_page_text  # noqa: E402
from src.validation.llm_judge import OLLAMA_MODEL, create_client, safe_judge_visit  # noqa: E402
from src.validation.validation_pipeline import load_split_model_rows, sanitize_page_text, validate_split  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="all")
    parser.add_argument("--without-llm", action="store_true", help="Run deterministic checks without OpenAI judge calls.")
    args = parser.parse_args()
    if not args.run:
        parser.error("Use --run to execute Stage 10 validation.")
    pages = {key: sanitize_page_text(text) for key, text in load_page_text(PROJECT_ROOT / "data" / "processed" / "page_text.jsonl").items()}
    client = None if args.without_llm else create_client()
    splits = ("train", "validation", "test") if args.split == "all" else (args.split,)
    results: dict[str, object] = {"provider": "Ollama", "model": OLLAMA_MODEL, "llm_enabled": client is not None, "splits": {}}
    for split in splits:
        reference, model_rows = load_split_model_rows(PROJECT_ROOT, split)
        judge = (lambda text, adjacent: safe_judge_visit(client, text, adjacent)) if client is not None else None
        results["splits"][split] = validate_split(reference, model_rows, pages, judge=judge)
    output = PROJECT_ROOT / "artifacts" / "reports" / "stage10_local_validation_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    report_lines = [
        "# Stage 10 AI Validation Layer", "", "## Execution", "",
        f"- Split(s): {', '.join(splits)}", f"- Local Ollama judge enabled: {client is not None}", f"- Model: {OLLAMA_MODEL}",
        "- Ground-truth labels and visit boundaries were not loaded; pair references came from existing ensemble prediction files.",
        "- Identity and ground-truth metadata were removed before deterministic checks and judge prompts.", "",
        "## Results", "",
        "| Split | Visits | Pass | Review required | Inconclusive | Model disagreements | Ensemble verified |", "|---|---:|---:|---:|---:|---:|---|",
    ]
    for split in splits:
        item = results["splits"][split]
        statuses = [visit["status"] for visit in item["visits"]]
        report_lines.append(f"| {split} | {item['visit_count']} | {statuses.count('PASS')} | {statuses.count('REVIEW_REQUIRED')} | {statuses.count('VALIDATION_INCONCLUSIVE')} | {item['agreement']['disagreements']} | {item['agreement']['ensemble_verified']} |")
    judge_items = [item for split in splits for visit in results["splits"][split]["visits"] for item in visit["evidence"] if item.get("source") == "llm_judge"]
    latencies = [item["latency_seconds"] for item in judge_items if isinstance(item.get("latency_seconds"), (int, float))]
    usages = [item["usage"] for item in judge_items if isinstance(item.get("usage"), dict)]
    successful = sum(item.get("response_valid") is True for item in judge_items)
    inconclusive = sum(item.get("response_valid") is not True for item in judge_items)
    totals = {field: sum(item.get(field) or 0 for item in usages) for field in ("input_tokens", "output_tokens", "total_tokens")}
    report_lines += ["", "## Judge execution", "", f"- Successful structured responses: {successful}", f"- Inconclusive or failed responses: {inconclusive}", f"- Total judge latency seconds: {sum(latencies):.3f}", f"- Average judge latency seconds: {sum(latencies) / len(latencies):.3f}" if latencies else "- Average judge latency seconds: N/A", f"- Usage: {json.dumps(totals) if usages else 'N/A'}", "", "## Limitations", "", "- Rule findings and LLM judgments are review aids, not proof of segmentation correctness.", "- Human-review rates, error catch rate, false-flag rate, and Cohen's kappa require Stage 11.", ""]
    report = PROJECT_ROOT / "reports" / "stage10_local_validation_report.md"
    report.write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "splits": list(splits), "llm_enabled": client is not None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
