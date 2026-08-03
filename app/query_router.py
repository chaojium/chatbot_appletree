from __future__ import annotations

from dataclasses import dataclass
import json
import re

from app.llm_client import generate_route_decision, llm_is_configured


LLM_ROUTES = {
    "catalog",
    "rag",
    "cross_state_summary",
    "topic_document_listing",
}
PROTECTED_RULE_ROUTES = {
    "structured_analytics",
    "state_year_coverage",
    "cross_state_metric",
    "cross_state_summary",
    "topic_document_listing",
}
LLM_CONFIDENCE_THRESHOLD = 0.70


@dataclass(frozen=True)
class RouteAdjudication:
    route: str
    confidence: float
    source: str
    reason: str


def resolve_ambiguous_route(
    question: str,
    requested_states: list[str],
    rule_route: str,
) -> RouteAdjudication:
    """Adjudicate only overlapping routes and otherwise preserve rule behavior."""
    if rule_route in PROTECTED_RULE_ROUTES or requested_states:
        return _rule_decision(rule_route)
    if not query_has_overlapping_route_signals(question, rule_route):
        return _rule_decision(rule_route)
    if not llm_is_configured():
        return _rule_decision(rule_route)

    try:
        decision = parse_route_decision(
            generate_route_decision(
                build_route_prompt(question, requested_states, rule_route)
            )
        )
    except Exception:
        return low_confidence_fallback(question, rule_route)

    if decision.confidence >= LLM_CONFIDENCE_THRESHOLD:
        return decision
    return low_confidence_fallback(question, rule_route)


def query_has_overlapping_route_signals(question: str, rule_route: str) -> bool:
    if rule_route not in {"catalog", "rag"}:
        return False
    lower = question.lower()
    has_repository_object = bool(
        re.search(r"\b(?:states?|aprs?|reports?|files?|pdfs?|documents?)\b", lower)
    )
    has_inventory_signal = bool(
        re.search(
            r"\b(?:indexed|uploaded|available|received|submitted|provided|"
            r"how many|number of|count of|list|which|what)\b",
            lower,
        )
    )
    has_content_signal = bool(
        re.search(
            r"\b(?:about|mention(?:s|ed|ing)?|contain(?:s|ed|ing)?|"
            r"describe(?:s|d|ing)?|discuss(?:es|ed|ing)?|with|activity|"
            r"activities|completed|conducted|topic|theme|work)\b",
            lower,
        )
    )
    has_cross_state_signal = bool(
        re.search(r"\b(?:which|what|all|each|every|across|among)\s+states?\b", lower)
    )
    return has_repository_object and has_inventory_signal and (
        has_content_signal or has_cross_state_signal
    )


def low_confidence_fallback(question: str, rule_route: str) -> RouteAdjudication:
    if safe_for_general_rag(question):
        return RouteAdjudication(
            route="rag",
            confidence=0.50,
            source="low_confidence_fallback",
            reason="Ambiguous specialized routing; using evidence-grounded general RAG.",
        )
    return _rule_decision(rule_route)


def safe_for_general_rag(question: str) -> bool:
    lower = re.sub(r"[-‐‑–—]+", " ", question.lower())
    exact_or_aggregate = bool(
        re.search(
            r"\b(?:how many|count|counts|total|totals|exactly|distinct|"
            r"compare|comparison|rank|ranking|highest|lowest|most|fewest)\b",
            lower,
        )
    )
    absence_or_complete = bool(
        re.search(
            r"\b(?:no|none|without|zero|every|all)\b.{0,80}\b(?:states?|activities)\b|"
            r"\b(?:states?|activities)\b.{0,80}\b(?:no|none|without|zero)\b",
            lower,
        )
    )
    unresolved_scope = bool(
        re.search(
            r"\b(?:these|those|selected|above|aforementioned)\s+states\b|"
            r"\b(?:both|all\s+(?:two|three|four|five|\d+))\s+states\b",
            lower,
        )
    )
    return not (exact_or_aggregate or absence_or_complete or unresolved_scope)


def build_route_prompt(
    question: str,
    requested_states: list[str],
    rule_route: str,
) -> str:
    state_scope = ", ".join(requested_states) if requested_states else "none explicitly named"
    return f"""Classify this APPLETREE chatbot question.

Allowed routes:
- catalog: inventory metadata only, such as available files, report counts, years, or state coverage.
- rag: an ordinary factual, explanatory, or state-specific content question answered from retrieved APR passages.
- cross_state_summary: positive evidence discovery or narrative synthesis across states.
- topic_document_listing: list report files that mention or discuss a requested content topic.

Never choose a route for exact aggregation, absence/completeness claims, or unresolved state scope; those are protected before this classifier.

Rule-based candidate: {rule_route}
Explicitly requested states: {state_scope}
Question: {question}

Return only:
{{"route":"one allowed route","confidence":0.0,"reason":"short routing reason"}}"""


def parse_route_decision(raw: str) -> RouteAdjudication:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    payload = json.loads(text)
    route = str(payload.get("route", "")).strip()
    if route not in LLM_ROUTES:
        raise ValueError(f"Unsupported LLM route: {route}")
    confidence = float(payload.get("confidence", 0.0))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Route confidence must be between 0 and 1.")
    return RouteAdjudication(
        route=route,
        confidence=confidence,
        source="llm",
        reason=str(payload.get("reason", "")).strip(),
    )


def _rule_decision(route: str) -> RouteAdjudication:
    return RouteAdjudication(
        route=route,
        confidence=1.0,
        source="rule",
        reason="Existing deterministic routing decision preserved.",
    )
