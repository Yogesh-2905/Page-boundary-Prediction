"""Local Ollama structured-output judge for reconstructed visit coherence."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

STATUS_VALUES = ("PASS", "REVIEW_REQUIRED", "VALIDATION_INCONCLUSIVE")
RISK_VALUES = ("LOW", "MEDIUM", "HIGH", "UNKNOWN")
ISSUE_VALUES = ("none", "possible_merge", "possible_split", "missing_or_ambiguous_information", "structural_inconsistency", "other")
OLLAMA_MODEL = "qwen3:4b"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_TIMEOUT_SECONDS = 120

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "validation_status": {"type": "string", "enum": list(STATUS_VALUES)},
        "risk_level": {"type": "string", "enum": list(RISK_VALUES)},
        "suspected_issue": {"type": "string", "enum": list(ISSUE_VALUES)},
        "explanation": {"type": "string"},
        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
        "human_review_required": {"type": "boolean"},
    },
    "required": ["validation_status", "risk_level", "suspected_issue", "explanation", "supporting_evidence", "human_review_required"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class OllamaClient:
    url: str = OLLAMA_CHAT_URL
    model: str = OLLAMA_MODEL
    timeout_seconds: float = OLLAMA_TIMEOUT_SECONDS

    def chat(self, prompt: str) -> dict[str, object]:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": JUDGE_SCHEMA,
            "options": {"temperature": 0, "num_predict": 256},
            "think": False,
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))


def create_client() -> OllamaClient:
    return OllamaClient()


def build_judge_prompt(visit_text: str, adjacent_context: Sequence[str] = ()) -> str:
    context = "\n\n".join(adjacent_context) if adjacent_context else "(none available)"
    return f"""Review the visible text of one reconstructed medical visit. This is a validation aid, not a ground-truth decision.

Return only the required JSON object. Do not infer hidden patient identity, encounter IDs, expected boundaries, or labels. Be conservative: ambiguous evidence must use VALIDATION_INCONCLUSIVE and may require human review.

Evaluate structural coherence, possible unintended merge or split, missing/ambiguous information, and whether human review is advisable. Keep the explanation under 40 words and supporting_evidence to at most 3 concise strings.

Reconstructed visit text:
{visit_text}

Relevant adjacent-page context:
{context}
"""


def parse_judge_response(response: Any) -> dict[str, object]:
    if isinstance(response, dict) and "message" in response:
        message = response.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Ollama response had an unexpected message structure")
        text = message["content"]
    elif getattr(response, "status", None) == "incomplete":
        raise ValueError("LLM judge response was incomplete")
    else:
        text = getattr(response, "output_text", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("LLM judge response did not contain output text")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("LLM judge response was not valid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != set(JUDGE_SCHEMA["required"]):
        raise ValueError("LLM judge response fields do not match the required schema")
    if payload["validation_status"] not in STATUS_VALUES or payload["risk_level"] not in RISK_VALUES or payload["suspected_issue"] not in ISSUE_VALUES:
        raise ValueError("LLM judge response contains an unsupported enum value")
    if not isinstance(payload["explanation"], str) or not payload["explanation"].strip():
        raise ValueError("LLM judge explanation must be non-empty")
    if not isinstance(payload["supporting_evidence"], list) or any(not isinstance(item, str) for item in payload["supporting_evidence"]):
        raise ValueError("LLM judge supporting_evidence must be a string list")
    if type(payload["human_review_required"]) is not bool:
        raise ValueError("LLM judge human_review_required must be boolean")
    return payload


def judge_visit(client: Any, visit_text: str, adjacent_context: Sequence[str] = ()) -> dict[str, object]:
    started = time.perf_counter()
    response = client.chat(build_judge_prompt(visit_text, adjacent_context))
    result = parse_judge_response(response)
    result["response_valid"] = True
    result["latency_seconds"] = time.perf_counter() - started
    if isinstance(response, dict):
        prompt_tokens, output_tokens = response.get("prompt_eval_count"), response.get("eval_count")
    else:
        prompt_tokens, output_tokens = None, None
    result["usage"] = {
        "input_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens if isinstance(prompt_tokens, int) and isinstance(output_tokens, int) else None,
    }
    return result


def safe_judge_visit(client: Any, visit_text: str, adjacent_context: Sequence[str] = ()) -> dict[str, object]:
    try:
        return judge_visit(client, visit_text, adjacent_context)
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
            "explanation": "The validation judge response could not be validated.",
            "supporting_evidence": [category],
            "human_review_required": True,
            "latency_seconds": None,
            "usage": None,
            "response_valid": False,
        }
