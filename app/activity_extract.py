"""Schema-validated LLM candidate extraction for the structured analytics store.

Candidates are evidence-bound and never become exact analytics facts until their
review status is accepted.  This module intentionally leaves aggregation to SQL.
"""
from __future__ import annotations

import json
import re
from typing import Iterable

from app.activity_store import add_activity_record, add_metric_observation, queue_page_review
from app.llm_client import generate_analyst_answer, llm_is_configured


PROMPT_VERSION = "activity-record-v1"
VALID_STATUSES = {"completed", "ongoing", "planned", "draft", "historical", "unknown"}


def normalized(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def canonical_activity_id(state: str, reporting_year: str | None, activity_name: str, category: str | None) -> str:
    raw = "-".join(part for part in [state, reporting_year or "unknown", category or "activity", activity_name] if part)
    return re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")


def parse_extraction_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("LLM extraction did not return a JSON object")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("LLM extraction payload is not an object")
    return payload


def extraction_prompt() -> str:
    return """Extract structured APR evidence from the supplied pages. Return JSON only:
{"activities":[{"state":"ST","source_file":"exact.pdf","reporting_year":"2025 or null","activity_name":"source label","category":"controlled category or null","status":"completed|ongoing|planned|draft|historical|unknown","quote":"exact contiguous source quote","page":1,"confidence":0.0}],"metrics":[{"state":"ST","source_file":"exact.pdf","reporting_year":"2025 or null","measure_label":"exact source label","category":"controlled category or null","value":0,"status":"completed|ongoing|planned|draft|historical|unknown","quote":"exact contiguous source quote","page":1,"confidence":0.0}]}

Rules: create a record only when the quote explicitly supports it. Keep Health Consultations, Letter Health Consultations, Public Health Assessments, and other qualified measures distinct. Do not combine, calculate, deduplicate, or infer counts. Use a reporting year only when explicit in the supplied evidence. For uncertain items use lower confidence; do not omit uncertainty."""


def _valid_quote(quote: str, evidence_by_page: dict[tuple[str, str, int], str], state: str, source_file: str, page: int) -> bool:
    text = evidence_by_page.get((state, source_file, page), "")
    return bool(quote and normalized(quote) in normalized(text))


def extract_candidates_for_batch(run_id: str, documents: Iterable[dict], retries: int = 2) -> dict:
    docs = list(documents)
    if not llm_is_configured():
        raise RuntimeError("LLM extraction requires configured Azure/OpenAI credentials")
    evidence = [
        {
            "state": doc["state"],
            "source_file": doc["source_file"],
            "page": doc["page"],
            "evidence_type": doc.get("evidence_type", "pdf_text"),
            "text": doc["text"],
        }
        for doc in docs
    ]
    evidence_by_page = {(doc["state"], doc["source_file"], int(doc["page"])): doc["text"] for doc in docs}
    last_error = None
    for _ in range(retries + 1):
        try:
            payload = parse_extraction_json(generate_analyst_answer(extraction_prompt(), evidence))
            break
        except Exception as exc:
            last_error = exc
    else:
        for doc in docs:
            queue_page_review(run_id, doc["source_file"], int(doc["page"]), f"LLM extraction failed after retries: {last_error}")
        return {"activities": 0, "metrics": 0, "invalid": len(docs), "error": str(last_error)}

    document_lookup = {(doc["state"], doc["source_file"], int(doc["page"])): doc for doc in docs}
    result = {"activities": 0, "metrics": 0, "invalid": 0}
    for kind, add_record in [("activities", add_activity_record), ("metrics", add_metric_observation)]:
        for candidate in payload.get(kind, []):
            if not isinstance(candidate, dict):
                result["invalid"] += 1
                continue
            state = str(candidate.get("state", "")).upper().strip()
            source_file = str(candidate.get("source_file", "")).strip()
            page = candidate.get("page")
            try:
                page = int(page)
            except (TypeError, ValueError):
                result["invalid"] += 1
                continue
            doc = document_lookup.get((state, source_file, page))
            quote = str(candidate.get("quote", "")).strip()
            status = str(candidate.get("status", "unknown")).lower().strip()
            if not doc or status not in VALID_STATUSES or not _valid_quote(quote, evidence_by_page, state, source_file, page):
                result["invalid"] += 1
                continue
            confidence = float(candidate.get("confidence", 0) or 0)
            base = {
                "run_id": run_id,
                "state": state,
                "reporting_year": candidate.get("reporting_year") or None,
                "source_file": doc["source_file"],
                "source_path": doc.get("source_path", ""),
                "page": page,
                "category": candidate.get("category") or None,
                "status": status,
                "quote": quote,
                "extraction_method": "llm",
                "confidence": confidence,
            }
            try:
                if kind == "activities":
                    name = str(candidate.get("activity_name", "")).strip()
                    add_record({**base, "activity_name": name, "canonical_activity_id": canonical_activity_id(state, base["reporting_year"], name, base["category"] )})
                else:
                    add_record({**base, "measure_label": str(candidate.get("measure_label", "")).strip(), "value": int(candidate.get("value"))})
                result[kind] += 1
            except (TypeError, ValueError):
                result["invalid"] += 1
    return result
