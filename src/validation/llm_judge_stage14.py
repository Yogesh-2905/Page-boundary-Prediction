"""Isolated Stage 14 Qwen judge with evidence-weighted review criteria."""

from __future__ import annotations

import json
import time
import urllib.error
from typing import Mapping, Sequence

from src.validation.llm_judge import OllamaClient, parse_judge_response


def build_judge_prompt_stage14(
    visit_text: str,
    adjacent_context: Sequence[str] = (),
    disagreement_evidence: Sequence[Mapping[str, object]] = (),
) -> str:
    """Build a prompt that separates visit evidence from contextual signals."""

    adjacent = "\n\n".join(adjacent_context) if adjacent_context else "(none available)"
    disagreement = json.dumps(list(disagreement_evidence), sort_keys=True) if disagreement_evidence else "[]"
    return f"""Review one reconstructed synthetic medical-record visit using only the supplied sanitized text.

Return only the required JSON object using the existing schema. Do not reveal chain-of-thought. Give a brief conclusion and concise evidence. Do not use hidden labels, ground truth, patient identity, encounter IDs, or other hidden metadata.

Evidence rules:
- Treat the reconstructed visit text as the primary evidence.
- Adjacent-page context is provided only to compare the visit boundary. It is not part of the reconstructed visit. A provider, department, date, signature, or note-style difference in adjacent context is not an internal contradiction.
- Repeated headings, repeated template sections, or repeated clinical content are common in these synthetic documents. Repetition alone is not evidence of a merge, split, or structural failure.
- A provider/date change alone is not evidence of an error. Require a concrete contradiction or visit-integrity consequence.
- Model disagreement is a review signal only. It is not proof of a wrong boundary or visit merge. Use it to focus inspection of the supplied page evidence.
- Do not infer missing facts or treat a possible concern as a confirmed error.

Decision criteria:
- PASS: the visit evidence is coherent and no concrete material visit-integrity or structural problem is shown. Harmless repetition, contextual referrals, provider/date variation, or disagreement without corroborating content belongs here.
- REVIEW_REQUIRED: concrete evidence shows a likely merge, material contradiction, page-sequence conflict, or another clearly explained issue affecting visit integrity. Name the exact evidence and why it matters.
- VALIDATION_INCONCLUSIVE: evidence is missing, unusable, or genuinely insufficient to decide whether a material issue exists. Do not use this merely because the document is repetitive or ambiguous in a minor way.

Reconstructed visit text (primary evidence; only these pages belong to the visit):
{visit_text}

Adjacent-page context (boundary comparison only; not part of the visit):
{adjacent}

Sanitized model-disagreement evidence (review signal only):
{disagreement}

Use at most 3 concise supporting_evidence strings and keep explanation under 40 words.
"""


def apply_stage14_decision_policy(result: Mapping[str, object]) -> dict[str, object]:
    """Validate evidence sufficiency and make review-required semantics deterministic."""

    normalized = dict(result)
    status = normalized.get("validation_status")
    evidence = normalized.get("supporting_evidence")
    if status in ("PASS", "REVIEW_REQUIRED") and not isinstance(evidence, list | tuple) or (
        status in ("PASS", "REVIEW_REQUIRED") and not any(isinstance(item, str) and item.strip() for item in evidence or [])
    ):
        raise ValueError("Stage 14 PASS/REVIEW_REQUIRED decisions require supporting evidence")
    if status == "VALIDATION_INCONCLUSIVE":
        normalized["human_review_required"] = True
    elif status == "REVIEW_REQUIRED":
        normalized["human_review_required"] = True
    elif status == "PASS":
        normalized["human_review_required"] = False
    return normalized


def judge_visit_stage14(
    client: OllamaClient,
    visit_text: str,
    adjacent_context: Sequence[str] = (),
    disagreement_evidence: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    started = time.perf_counter()
    response = client.chat(build_judge_prompt_stage14(visit_text, adjacent_context, disagreement_evidence))
    result = apply_stage14_decision_policy(parse_judge_response(response))
    result["response_valid"] = True
    result["latency_seconds"] = time.perf_counter() - started
    prompt_tokens = response.get("prompt_eval_count") if isinstance(response, dict) else None
    output_tokens = response.get("eval_count") if isinstance(response, dict) else None
    result["usage"] = {
        "input_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens if isinstance(prompt_tokens, int) and isinstance(output_tokens, int) else None,
    }
    return result


def safe_judge_visit_stage14(
    client: OllamaClient,
    visit_text: str,
    adjacent_context: Sequence[str] = (),
    disagreement_evidence: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    try:
        return judge_visit_stage14(client, visit_text, adjacent_context, disagreement_evidence)
    except Exception as exc:
        if isinstance(exc, urllib.error.HTTPError):
            category = f"ollama_http_{exc.code}"
        elif isinstance(exc, (urllib.error.URLError, TimeoutError)):
            category = "ollama_unavailable_or_timeout"
        elif isinstance(exc, (json.JSONDecodeError, ValueError)):
            category = "invalid_or_incomplete_response"
        else:
            category = "local_judge_validation"
        return {
            "validation_status": "VALIDATION_INCONCLUSIVE",
            "risk_level": "UNKNOWN",
            "suspected_issue": "other",
            "explanation": "The Stage 14 local judge response could not be validated.",
            "supporting_evidence": [category],
            "human_review_required": True,
            "response_valid": False,
            "latency_seconds": None,
            "usage": None,
        }
