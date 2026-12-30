"""Stage 10B Qwen judge with explicit review criteria and disagreement context."""

from __future__ import annotations

import json
import time
import urllib.error
from typing import Any, Mapping, Sequence

from src.validation.llm_judge import JUDGE_SCHEMA, OllamaClient, OLLAMA_MODEL, create_client, parse_judge_response


def build_judge_prompt_stage10b(
    visit_text: str,
    adjacent_context: Sequence[str] = (),
    disagreement_evidence: Sequence[Mapping[str, object]] = (),
) -> str:
    context = "\n\n".join(adjacent_context) if adjacent_context else "(none available)"
    disagreement = json.dumps(list(disagreement_evidence), sort_keys=True) if disagreement_evidence else "[]"
    return f"""Review one reconstructed medical visit using only the supplied sanitized visible text and adjacent context.

Return only the required JSON object using the exact schema. Do not infer patient identity, encounter IDs, hidden labels, expected boundaries, or ground truth. Do not provide chain-of-thought; provide concise evidence-based explanations only.

Decision criteria:
- PASS: the supplied evidence is reasonably consistent, sufficient to assess the visit, and shows no material merge or structural concern.
- REVIEW_REQUIRED: concrete evidence suggests a possible merge, a meaningful structural inconsistency, conflicting dates/departments/providers/note structures, or a model disagreement requiring human inspection. Provider or department changes alone are not proof of an error.
- VALIDATION_INCONCLUSIVE: evidence is genuinely missing, corrupted, unusable, or contradictory such that a meaningful assessment cannot be made.
Do not classify every ambiguity as inconclusive. Use REVIEW_REQUIRED for concrete concerns, and do not force PASS.

Reconstructed visit text:
{visit_text}

Relevant adjacent-page context:
{context}

Relevant sanitized model-disagreement evidence for this visit only:
{disagreement}

Keep the explanation under 40 words and supporting_evidence to at most 3 concise strings.
"""


def judge_visit_stage10b(
    client: OllamaClient,
    visit_text: str,
    adjacent_context: Sequence[str] = (),
    disagreement_evidence: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    started = time.perf_counter()
    response = client.chat(build_judge_prompt_stage10b(visit_text, adjacent_context, disagreement_evidence))
    result = parse_judge_response(response)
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


def safe_judge_visit_stage10b(
    client: OllamaClient,
    visit_text: str,
    adjacent_context: Sequence[str] = (),
    disagreement_evidence: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    try:
        return judge_visit_stage10b(client, visit_text, adjacent_context, disagreement_evidence)
    except Exception as exc:
        if isinstance(exc, urllib.error.HTTPError):
            category = f"ollama_http_{exc.code}"
        elif isinstance(exc, (urllib.error.URLError, TimeoutError)):
            category = "ollama_unavailable_or_timeout"
        elif isinstance(exc, json.JSONDecodeError):
            category = "invalid_json"
        elif isinstance(exc, ValueError):
            category = "invalid_or_incomplete_response"
        else:
            category = "local_judge_validation"
        return {
            "validation_status": "VALIDATION_INCONCLUSIVE",
            "risk_level": "UNKNOWN",
            "suspected_issue": "other",
            "explanation": "The Stage 10B local judge response could not be validated.",
            "supporting_evidence": [category],
            "human_review_required": True,
            "response_valid": False,
            "latency_seconds": None,
            "usage": None,
        }
