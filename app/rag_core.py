from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from typing import Iterable

from app.llm_client import generate_analyst_answer, llm_is_configured
from app.vector_store import VectorSearchIndex


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "with", "about", "all",
    "any", "did", "does", "do", "show", "give", "summarize", "summary",
    "number", "people",
}

CHAT_RETRIEVAL_LIMIT = 20
CHAT_EVIDENCE_LIMIT = 20
CROSS_STATE_SUMMARY_BATCH_SIZE = 8
CROSS_STATE_SUMMARY_EVIDENCE_PER_STATE = 3
CROSS_STATE_VALIDATION_EVIDENCE_PER_STATE = 3
CROSS_STATE_CANDIDATE_EVIDENCE_PER_STATE = 8
DYNAMIC_TOPIC_PROFILE_CACHE: dict[str, "DynamicTopicProfile"] = {}

STATE_PATTERN = re.compile(r"\b([A-Z]{2})\b")
STATE_CONTEXT_PATTERN = re.compile(r"\b(?:state\s+([A-Za-z]{2})|([A-Za-z]{2})\s+state)\b")
YEAR_PATTERN = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
CITATION_PATTERN = re.compile(
    r"(?<![A-Za-z])\[?([A-Z]{2}\s+[A-Z0-9][^,\]\[\n]{0,80}?\.pdf),\s*pages?\s+([0-9,\sand-]+)\]?",
    re.IGNORECASE,
)
CATALOG_ACTION_PATTERNS = [
    re.compile(r"\bhow many\b", re.IGNORECASE),
    re.compile(r"\b(?:number|count|total)\s+of\b", re.IGNORECASE),
    re.compile(r"\b(?:list|show|provide|give|return|name)\b", re.IGNORECASE),
    re.compile(r"\btell\s+me\b", re.IGNORECASE),
    re.compile(r"\b(?:what|which)\b", re.IGNORECASE),
]
CATALOG_OBJECT_PATTERNS = [
    re.compile(r"\baprs?\b", re.IGNORECASE),
    re.compile(r"\bannual performance reports?\b", re.IGNORECASE),
    re.compile(r"\b(?:pdfs?|files?|documents?|reports?)\b", re.IGNORECASE),
    re.compile(r"\b(?:state|states)\b", re.IGNORECASE),
    re.compile(r"\b(?:abbreviation|abbreviations|full names?|state names?)\b", re.IGNORECASE),
]
CATALOG_CONTEXT_PATTERNS = [
    re.compile(r"\b(?:indexed|uploaded|available|included|received|submitted|provided)\b", re.IGNORECASE),
    re.compile(r"\b(?:database|repository|corpus|collection|knowledge base|files?)\b", re.IGNORECASE),
    re.compile(r"\b(?:in|for)\s+20\d{2}\b", re.IGNORECASE),
    re.compile(r"\b(?:stand for|mean)\b", re.IGNORECASE),
]
PLURAL_INVENTORY_OBJECT_PATTERN = re.compile(
    r"\b(?:states|aprs|annual performance reports|pdfs|files|documents|reports)\b",
    re.IGNORECASE,
)
CATALOG_CONTENT_EXCLUSIONS = [
    re.compile(r"\bwhat\s+(?:does|did)\s+.+\s+report\s+(?:about|on|for)\b", re.IGNORECASE),
    re.compile(r"\b(?:heat|health education)\b", re.IGNORECASE),
    re.compile(r"\b(?:technical assistance|tas?)\b", re.IGNORECASE),
    re.compile(r"\b(?:soilshop|soil shop)\b", re.IGNORECASE),
    re.compile(r"\b(?:health consultation|public health assessment|pha|hc)\b", re.IGNORECASE),
    re.compile(r"\b(?:cspece|choose safe places)\b", re.IGNORECASE),
    re.compile(r"\b(?:people reached|people educated|visitors|participants|attendees)\b", re.IGNORECASE),
    re.compile(r"\b(?:vapor intrusion|soil vapor|soil gas|indoor air)\b", re.IGNORECASE),
    re.compile(r"\b(?:success story|success stories)\b", re.IGNORECASE),
    re.compile(r"\b(?:activity|activities|summarize|summary|compare|extract|report for)\b", re.IGNORECASE),
]
STATE_NAME_TO_CODE = {
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Florida": "FL",
    "Georgia": "GA",
    "Idaho": "ID",
    "Illinois": "IL",
    "Louisiana": "LA",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Missouri": "MO",
    "Montana": "MT",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "Ohio": "OH",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Virginia": "VA",
    "Washington": "WA",
    "Wisconsin": "WI",
}
CODE_TO_STATE_NAME = {code: name for name, code in STATE_NAME_TO_CODE.items()}
CATEGORY_TERMS = {
    "HEAT": ["heat", "health education"],
    "TA": ["technical assistance", "technical assist", "tas"],
    "soilSHOP": ["soilshop", "soil shop"],
    "HC/PHA": ["health consultation", "public health assessment", "pha", "hc"],
    "CSPECE": ["cspece", "choose safe places", "early care and education"],
    "people reached": [
        "number of people reached",
        "people reached",
        "people educated",
        "estimated attendance",
        "attendance",
        "visitors",
        "participants",
        "attendees",
        "community members",
        "hard copy material",
        "electronic material",
    ],
    "other activities": ["success stories", "outreach", "public meetings", "trainings", "workgroups"],
}
TOPIC_EXPANSIONS = {
    "vapor intrusion": [
        "vapor intrusion",
        "vapour intrusion",
        "soil vapor",
        "soil gas",
        "indoor air",
        "vi",
    ],
    "soilshop": ["soilshop", "soil shop"],
    "success stories": ["success story", "success stories"],
    "cspece": ["cspece", "choose safe places", "early care and education"],
}
TOPIC_PROFILES = {
    "vapor_intrusion": {
        "triggers": ["vapor intrusion", "vapour intrusion", "soil vapor", "soil gas", "indoor air", "vi"],
        "exact_phrases": ["vapor intrusion", "vapour intrusion", "soil vapor", "soil gas", "sub-slab", "sub slab"],
        "word_patterns": [r"\bvi\b"],
        "evidence_terms": [
            "volatile organic",
            "trichloro",
            "tetrachloro",
            "dry cleaner",
            "dry-cleaner",
            "former dry cleaner",
            "chlorinated",
            "chlorinated solvent",
            "contaminant plume",
            "groundwater plume",
            "sub-slab",
            "sub slab",
            "indoor air contamination",
        ],
        "evidence_patterns": [r"\b(?:tce|pce|voc|vocs|coc|cocs)\b"],
        "activity_context_terms": [
            "child care",
            "childcare",
            "day care",
            "daycare",
            "ece",
            "early care",
            "school",
            "residential",
            "home",
            "building",
            "indoor air",
            "soil gas",
            "sub-slab",
            "sub slab",
            "mitigation",
            "air sampling",
            "monitoring well",
            "groundwater",
            "plume",
        ],
    }
}


@dataclass(frozen=True)
class DynamicTopicProfile:
    topic_label: str
    include_terms: tuple[str, ...] = ()
    related_concepts: tuple[str, ...] = ()
    activity_terms: tuple[str, ...] = ()
    exclude_terms: tuple[str, ...] = ()
    source: str = "fallback"

    @property
    def all_match_terms(self) -> list[str]:
        return unique_preserve_order(
            [
                *self.include_terms,
                *self.related_concepts,
                self.topic_label,
            ]
        )
REACH_FACT_PATTERNS = [
    re.compile(
        r"\bestimated attendance of\s+"
        r"(?:over|approximately|about|at least|more than)?\s*[\d,]+(?:\.\d+)?\s+visitors?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:over|approximately|about|at least|more than)\s+"
        r"[\d,]+(?:\.\d+)?\s+(?:visitors?|participants|attendees)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b[\d,]+(?:\.\d+)?\s+(?:visitors?|participants|attendees)\b",
        re.IGNORECASE,
    ),
]


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def query_tokens_for_search(query: str) -> list[str]:
    tokens = tokenize(query)
    lower_query = query.lower()
    for category, terms in CATEGORY_TERMS.items():
        if (
            category.lower() in lower_query
            or any(term in lower_query for term in terms)
            or (category == "people reached" and mentions_people_reached_intent(lower_query))
        ):
            tokens.extend(tokenize(" ".join(terms)))
    return tokens


def compact_text(text: str, limit: int = 480) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    end = text.rfind(" ", 0, limit)
    return text[: end if end > 120 else limit].rstrip() + "..."


def sentence_around(text: str, start: int, end: int, limit: int = 420) -> str:
    left_candidates = [text.rfind(".", 0, start), text.rfind("\n", 0, start)]
    left = max(left_candidates)
    left = 0 if left < 0 else left + 1
    right_candidates = [pos for pos in [text.find(".", end), text.find("\n", end)] if pos >= 0]
    right = min(right_candidates) + 1 if right_candidates else min(len(text), end + 220)
    return compact_text(text[left:right], limit)


def clean_page_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^\d+\s*\|\s*P\s*a\s*g\s*e\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\d+\s+", "", text)
    return text


def infer_state_from_name(name: str) -> str:
    match = re.match(r"^([A-Z]{2})\b", name)
    if match:
        return match.group(1)
    match = re.search(r"\b([A-Z]{2})\b", name)
    return match.group(1) if match else "UNK"


def detect_years(text: str) -> list[str]:
    return unique_preserve_order(YEAR_PATTERN.findall(text))


def detect_states(question: str, known_states: Iterable[str]) -> list[str]:
    known = set(known_states)
    states = []

    def add_state(code: str) -> None:
        code = code.upper()
        if code in known and code not in states:
            states.append(code)

    for code in STATE_PATTERN.findall(question):
        add_state(code)

    for match in STATE_CONTEXT_PATTERN.finditer(question):
        for code in match.groups():
            if code:
                add_state(code)

    for name, code in STATE_NAME_TO_CODE.items():
        if code in known and re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE):
            add_state(code)

    return states


def matches_any(patterns: Iterable[re.Pattern], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def is_catalog_question(question: str) -> bool:
    return classify_query_intent(question, []).route in {"catalog", "state_year_coverage"}


def asks_for_file_listing(question: str) -> bool:
    lower = question.lower()
    mentions_file_object = bool(re.search(r"\b(?:files?|pdfs?|documents?|reports?)\b", lower))
    if not mentions_file_object:
        return False
    return bool(
        re.search(r"\b(?:list|show|provide|give|return|name)\b", lower)
        or re.search(r"\b(?:what|which)\s+(?:all\s+)?(?:files?|pdfs?|documents?|reports?)\b", lower)
        or re.search(r"\b(?:each|every|all)\s+(?:file|pdf|document|report)\b", lower)
        or re.search(r"\b(?:file|pdf|document|report)\s+names?\b", lower)
        or re.search(r"\bfilenames?\b", lower)
        or re.search(r"\bwith\s+(?:each\s+)?(?:file|pdf|document|report)\s+names?\b", lower)
        or re.search(r"\bnames?\s+of\s+(?:the\s+)?(?:files?|pdfs?|documents?|reports?)\b", lower)
    )


def classify_query_intent(question: str, requested_states: list[str]) -> QueryIntent:
    lower = question.lower()
    requested_years = tuple(detect_years(question))
    wants_files = asks_for_file_listing(question)
    wants_full_names = any(
        phrase in lower
        for phrase in [
            "full name",
            "full names",
            "state name",
            "state names",
            "stand for",
            "abbreviation",
            "abbreviations",
        ]
    )
    wants_states = "state" in lower or "states" in lower

    has_action = matches_any(CATALOG_ACTION_PATTERNS, question)
    has_object = matches_any(CATALOG_OBJECT_PATTERNS, question)
    has_context = matches_any(CATALOG_CONTEXT_PATTERNS, question)
    has_content_topic = matches_any(CATALOG_CONTENT_EXCLUSIONS, question)
    has_plural_inventory_object = bool(PLURAL_INVENTORY_OBJECT_PATTERN.search(question))
    has_metadata_metric_intent = is_metadata_metric_question(question)
    mentions_report_inventory = bool(
        re.search(
            r"\b(?:aprs?|annual performance reports?|pdfs?|files?|documents?|reports?)\b",
            question,
            re.IGNORECASE,
        )
    )
    mentions_only_states = wants_states and not mentions_report_inventory
    has_year_coverage_intent = bool(
        re.search(
            r"\b(?:several|multiple|multi-year|multiyear|more than one|more than 1|"
            r"across years?|by year|per year|yearly|years?)\b",
            lower,
        )
    )
    has_cross_state_summary_intent = bool(
        re.search(r"\b(?:summarize|summary|describe|overview|detail|explain)\b", lower)
        and re.search(r"\b(?:all|each|every|by|per)\s+states?\b|\bstates?\s*(?:by\s*states?)?\b", lower)
        and extract_cross_state_topic(question)
        and not requested_states
    )
    has_document_topic_listing_intent = is_document_topic_listing_question(question)
    has_inventory_only_report_count_intent = is_inventory_only_report_count_question(question)

    wants_full_state_names = bool(
        re.search(r"\bfull\s+(?:state\s+)?names?\b", question, re.IGNORECASE)
        or re.search(r"\bstate\s+abbreviations?\b.*\b(?:stand for|mean)\b", question, re.IGNORECASE)
    )
    if wants_full_state_names:
        return QueryIntent(
            route="catalog",
            requested_years=requested_years,
            wants_states=True,
            wants_files=wants_files,
            wants_full_names=True,
        )

    if (
        has_year_coverage_intent
        and wants_states
        and mentions_report_inventory
        and not requested_years
        and not has_content_topic
        and not requested_states
    ):
        return QueryIntent(
            route="state_year_coverage",
            requested_years=requested_years,
            wants_states=True,
            wants_files=wants_files,
            wants_full_names=wants_full_names,
        )

    if has_cross_state_summary_intent:
        return QueryIntent(route="cross_state_summary", requested_years=requested_years)

    if has_inventory_only_report_count_intent:
        return QueryIntent(
            route="catalog",
            requested_years=requested_years,
            wants_states=wants_states,
            wants_files=wants_files,
            wants_full_names=wants_full_names,
        )

    if requested_states and is_document_analysis_task_question(question):
        return QueryIntent(route="rag", requested_years=requested_years)

    if has_content_topic and requested_states:
        return QueryIntent(route="rag", requested_years=requested_years)

    if has_metadata_metric_intent and has_object:
        return QueryIntent(
            route="catalog",
            requested_years=requested_years,
            wants_states=wants_states,
            wants_files=wants_files,
            wants_full_names=wants_full_names,
        )

    if is_state_topic_question(question) and not requested_states:
        return QueryIntent(route="cross_state_summary", requested_years=requested_years)

    if has_document_topic_listing_intent and not requested_states:
        return QueryIntent(route="topic_document_listing", requested_years=requested_years)

    if has_content_topic:
        return QueryIntent(route="rag", requested_years=requested_years)

    if not has_object:
        return QueryIntent(route="rag", requested_years=requested_years)

    has_inventory_intent = has_action or (has_context and has_plural_inventory_object)
    if not has_inventory_intent:
        return QueryIntent(route="rag", requested_years=requested_years)

    # State-only inventory questions need repository context so content questions
    # like "which states have vapor intrusion" stay on the exhaustive scan route.
    if mentions_only_states and not has_context:
        return QueryIntent(route="rag", requested_years=requested_years)

    return QueryIntent(
        route="catalog",
        requested_years=requested_years,
        wants_states=wants_states,
        wants_files=wants_files,
        wants_full_names=wants_full_names,
    )


def is_cross_state_scan_question(question: str, requested_states: list[str]) -> bool:
    if requested_states:
        return False
    if is_catalog_question(question):
        return False
    return is_state_topic_question(question)


def is_state_topic_question(question: str) -> bool:
    if not re.search(r"\bstates?\b", question, re.IGNORECASE):
        return False
    topic = extract_cross_state_topic(question)
    if not topic:
        return False
    topic_tokens = [token for token in tokenize(topic) if token not in STOPWORDS]
    if not topic_tokens:
        return False
    inventory_only_terms = {
        "indexed",
        "uploaded",
        "available",
        "included",
        "received",
        "submitted",
        "provided",
        "database",
        "repository",
        "corpus",
        "collection",
        "files",
        "documents",
        "reports",
    }
    return not all(token in inventory_only_terms for token in topic_tokens)


def is_document_topic_listing_question(question: str) -> bool:
    lower = question.lower()
    if not re.search(r"\b(?:reports?|documents?|files?|pdfs?|aprs?)\b", lower):
        return False
    if not re.search(
        r"\b(?:mention|mentions|mentioned|use|uses|used|using|discuss|discusses|describe|describes|contain|contains|include|includes|reference|references|related to|about)\b",
        lower,
    ):
        return False
    topic = extract_cross_state_topic(question)
    topic_tokens = [token for token in tokenize(topic) if token not in STOPWORDS]
    if not topic_tokens:
        return False
    inventory_only_terms = {
        "indexed",
        "uploaded",
        "available",
        "included",
        "received",
        "submitted",
        "provided",
        "database",
        "repository",
        "corpus",
        "collection",
        "files",
        "documents",
        "reports",
        "pdfs",
        "aprs",
    }
    return not all(token in inventory_only_terms for token in topic_tokens)


def has_report_content_condition(question: str) -> bool:
    lower = question.lower()
    if re.search(
        r"\b(?:mention|mentions|mentioned|mentioning|include|includes|included|including|contain|contains|contained|containing|discuss|discusses|discussed|discussing|about|related to|with)\b",
        lower,
    ):
        topic = extract_cross_state_topic(question)
        topic_tokens = [token for token in tokenize(topic) if token not in STOPWORDS]
        inventory_only_terms = {
            "indexed",
            "uploaded",
            "available",
            "included",
            "received",
            "submitted",
            "provided",
            "database",
            "repository",
            "corpus",
            "collection",
            "files",
            "documents",
            "reports",
            "pdfs",
            "aprs",
        }
        if topic_tokens and not all(token in inventory_only_terms for token in topic_tokens):
            return True
    return bool(matches_any(CATALOG_CONTENT_EXCLUSIONS, question))


def is_inventory_only_report_count_question(question: str) -> bool:
    lower = question.lower()
    if has_report_content_condition(question):
        return False
    asks_count_or_list = bool(
        re.search(r"\bhow many\b", lower)
        or re.search(r"\b(?:number|count|total)\s+of\b", lower)
        or re.search(r"\b(?:which|what|list|show|name)\b", lower)
    )
    mentions_report_object = bool(
        re.search(r"\b(?:states?|aprs?|annual performance reports?|reports?|documents?|files?|pdfs?)\b", lower)
    )
    mentions_submission_inventory = bool(
        re.search(r"\b(?:submitted|provided|received|uploaded|indexed|available|included|have|has)\b", lower)
    )
    return asks_count_or_list and mentions_report_object and mentions_submission_inventory


def is_document_analysis_task_question(question: str) -> bool:
    lower = question.lower()
    structural_cues = [
        r"\bobjective\s*:",
        r"\brole\s*:",
        r"\btask\s*:",
        r"\bprovide summary\b",
        r"\bgenerate\s+(?:a\s+)?(?:report|summary|table)\b",
        r"\bcreate\s+(?:the\s+following\s+)?table\b",
        r"\bextract only\b",
        r"\breturn ['\"]?not found['\"]?",
        r"\bdo not infer\b",
        r"\bonly the findings\b",
    ]
    content_cues = [
        r"\bhealth education\b|\bheat\b",
        r"\btechnical assistance\b|\bta\b",
        r"\bsoilshop\b|\bsoil shop\b",
        r"\bhealth consultations?\b|\bpublic health assessments?\b|\bpha\b",
        r"\bcspece\b|\bchoose safe places\b",
        r"\bpeople reached\b",
        r"\bother activities\b",
    ]
    has_structural_cue = any(re.search(pattern, lower) for pattern in structural_cues)
    content_cue_count = sum(1 for pattern in content_cues if re.search(pattern, lower))
    return has_structural_cue and content_cue_count >= 2


def extract_cross_state_topic(question: str) -> str:
    topic = question.lower()
    topic = re.sub(r"\b(in|for)\s+20\d{2}\b", " ", topic)
    topic = re.sub(r"\b(apr|aprs|appletree|annual performance reports?|reports?|documents?|files?|pdfs?)\b", " ", topic)
    topic = re.sub(
        r"\b(which|what|list|show|name|identify|find|tell|summarize|summary|describe|overview|detail|explain|all|each|every|"
        r"the|states?|have|had|has|with|that|reported|reporting|report|mention|mentions|mentioned|"
        r"activity|activities|related|to|for|by|per|using|use|uses|used|of)\b",
        " ",
        topic,
    )
    topic = re.sub(r"[^a-z0-9\s/-]", " ", topic)
    topic = re.sub(r"\s+", " ", topic).strip()
    return topic


def topic_terms(topic: str) -> list[str]:
    normalized = topic.lower().strip()
    terms: list[str] = []
    for key, values in TOPIC_EXPANSIONS.items():
        if topic_expansion_matches(normalized, key, values):
            terms.extend(values)
    if normalized:
        terms.append(normalized)
    return unique_preserve_order([term for term in terms if term])


def topic_expansion_matches(normalized_topic: str, key: str, values: list[str]) -> bool:
    if key in normalized_topic:
        return True
    for value in values:
        normalized_value = value.lower()
        if len(normalized_value) <= 3:
            if re.search(rf"\b{re.escape(normalized_value)}\b", normalized_topic):
                return True
            continue
        if normalized_value in normalized_topic:
            return True
    return False


def normalize_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def build_dynamic_topic_profile(question: str, topic: str) -> DynamicTopicProfile:
    topic_label = topic.strip() or "the requested topic"
    fallback = DynamicTopicProfile(
        topic_label=topic_label,
        include_terms=tuple(topic_terms(topic_label)),
        activity_terms=(
            "activity",
            "activities",
            "assessment",
            "consultation",
            "technical assistance",
            "review",
            "sampling",
            "investigation",
            "meeting",
            "outreach",
            "education",
            "training",
            "planned",
            "completed",
            "provided",
            "conducted",
        ),
        source="fallback",
    )
    cache_key = topic_label.lower()
    if cache_key in DYNAMIC_TOPIC_PROFILE_CACHE:
        return DYNAMIC_TOPIC_PROFILE_CACHE[cache_key]
    if not llm_is_configured():
        DYNAMIC_TOPIC_PROFILE_CACHE[cache_key] = fallback
        return fallback

    profile_question = (
        "Create a high-recall topic matching profile for an APPLETREE APR cross-state search.\n"
        f"User question: {question}\n"
        f"Extracted topic: {topic_label}\n"
        "Return only JSON with this shape:\n"
        "{"
        '"topic_label":"short label",'
        '"include_terms":["exact phrases, acronyms, synonyms likely to appear in APR text"],'
        '"related_concepts":["closely related concepts that may indicate the topic"],'
        '"activity_terms":["words that indicate a real state activity, action, review, assessment, consultation, sampling, meeting, investigation, outreach, education, planned work, or completed work"],'
        '"exclude_terms":["phrases that usually indicate generic scope, unrelated mentions, or absence of evidence"]'
        "}\n"
        "Keep each list short and specific. Do not include state names. Do not include broad words like state, report, document, APR, program, or activity as include_terms."
    )
    try:
        raw = generate_analyst_answer(profile_question, [])
        profile = parse_dynamic_topic_profile(raw, fallback)
    except Exception:
        profile = fallback
    DYNAMIC_TOPIC_PROFILE_CACHE[cache_key] = profile
    return profile


def parse_dynamic_topic_profile(raw: str, fallback: DynamicTopicProfile) -> DynamicTopicProfile:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    payload = json.loads(text)
    if not isinstance(payload, dict):
        return fallback

    def clean_terms(values: object, max_items: int) -> tuple[str, ...]:
        if not isinstance(values, list):
            return ()
        cleaned: list[str] = []
        blocked = {
            "apr",
            "appletree",
            "report",
            "reports",
            "document",
            "documents",
            "pdf",
            "pdfs",
            "state",
            "states",
            "program",
            "activity",
            "activities",
        }
        for value in values:
            term = re.sub(r"\s+", " ", str(value).lower()).strip()
            if not term or term in blocked or len(term) < 2:
                continue
            cleaned.append(term)
        return tuple(unique_preserve_order(cleaned)[:max_items])

    label = re.sub(r"\s+", " ", str(payload.get("topic_label") or fallback.topic_label)).strip()
    include_terms = clean_terms(payload.get("include_terms"), 18)
    related_concepts = clean_terms(payload.get("related_concepts"), 18)
    activity_terms = clean_terms(payload.get("activity_terms"), 18) or fallback.activity_terms
    exclude_terms = clean_terms(payload.get("exclude_terms"), 12)
    if not include_terms:
        include_terms = fallback.include_terms
    return DynamicTopicProfile(
        topic_label=label or fallback.topic_label,
        include_terms=include_terms,
        related_concepts=related_concepts,
        activity_terms=activity_terms,
        exclude_terms=exclude_terms,
        source="llm",
    )


def text_matches_dynamic_topic_profile(text: str, profile: DynamicTopicProfile) -> bool:
    lower = normalize_match_text(text)
    if any(term and term in lower for term in profile.exclude_terms):
        return False

    match_terms = profile.all_match_terms
    if not match_terms:
        return False

    has_direct_topic_match = any(
        (re.search(rf"\b{re.escape(term)}\b", lower) if len(term) <= 4 else term in lower)
        for term in match_terms
    )
    if has_direct_topic_match:
        return True

    concept_tokens = {
        token
        for term in match_terms
        for token in tokenize(term)
        if token not in STOPWORDS and len(token) > 3
    }
    text_tokens = set(tokenize(lower))
    overlap = len(concept_tokens & text_tokens)
    if overlap < 2:
        return False

    activity_terms = profile.activity_terms
    return any(term in lower for term in activity_terms)


def text_matches_topic(text: str, terms: list[str]) -> bool:
    lower = normalize_match_text(text)
    for profile in active_topic_profiles(terms):
        if text_matches_topic_profile(text, profile):
            return True

    for term in terms:
        if term == "vi":
            if re.search(r"\bvi\b", lower):
                return True
            continue
        if term in lower:
            return True
    return False


def topic_candidate_score(
    text: str,
    terms: list[str],
    dynamic_profile: DynamicTopicProfile | None = None,
) -> float:
    lower = normalize_match_text(text)
    score = 0.0
    for term in terms:
        normalized_term = normalize_match_text(term)
        if not normalized_term:
            continue
        if normalized_term == "vi":
            if re.search(r"\bvi\b", lower):
                score += 8.0
            continue
        if normalized_term in lower:
            score += 10.0 if " " in normalized_term else 4.0

    for profile in active_topic_profiles(terms):
        if text_matches_topic_profile(text, profile):
            score += 6.0

    if dynamic_profile:
        for term in dynamic_profile.activity_terms:
            normalized_term = normalize_match_text(term)
            if normalized_term and normalized_term in lower:
                score += 1.0
        concept_tokens = {
            token
            for term in dynamic_profile.all_match_terms
            for token in tokenize(term)
            if token not in STOPWORDS and len(token) > 3
        }
        score += min(4.0, float(len(concept_tokens & set(tokenize(lower)))))
    return score


def active_topic_profiles(terms: list[str]) -> list[dict]:
    normalized_terms = [term.lower() for term in terms]
    profiles = []
    for profile in TOPIC_PROFILES.values():
        triggers = [str(term).lower() for term in profile.get("triggers", [])]
        if any(trigger in normalized_terms for trigger in triggers):
            profiles.append(profile)
            continue
        if any(
            len(trigger) > 3 and (trigger in term or term in trigger)
            for trigger in triggers
            for term in normalized_terms
        ):
            profiles.append(profile)
    return profiles


def text_matches_topic_profile(text: str, profile: dict) -> bool:
    lower = text.lower()
    exact_phrases = [str(term).lower() for term in profile.get("exact_phrases", [])]
    if any(term in lower for term in exact_phrases):
        return True

    if any(re.search(str(pattern), text, re.IGNORECASE) for pattern in profile.get("word_patterns", [])):
        return True

    evidence_terms = [str(term).lower() for term in profile.get("evidence_terms", [])]
    evidence_patterns = [str(pattern) for pattern in profile.get("evidence_patterns", [])]
    activity_context_terms = [str(term).lower() for term in profile.get("activity_context_terms", [])]
    has_evidence_term = any(term in lower for term in evidence_terms) or any(
        re.search(pattern, text, re.IGNORECASE) for pattern in evidence_patterns
    )
    has_activity_context = any(term in lower for term in activity_context_terms)
    return has_evidence_term and has_activity_context


def filter_topic_candidates_locally(
    topic_label: str,
    grouped: dict[str, list[SearchResult]],
    max_per_state: int,
) -> tuple[dict[str, list[SearchResult]], dict[str, str]]:
    terms = topic_terms(topic_label)
    if not active_topic_profiles(terms):
        return {state: results[:max_per_state] for state, results in grouped.items()}, {}

    filtered: dict[str, list[SearchResult]] = {}
    rejected: dict[str, str] = {}
    for state, state_results in grouped.items():
        supported_results = [
            result
            for result in state_results
            if result_supports_topic_activity(topic_label, result.text)
        ]
        if supported_results:
            filtered[state] = supported_results[:max_per_state]
        else:
            rejected[state] = (
                "keyword/profile matches were present, but the indexed evidence did not describe "
                f"a state activity directly related to {topic_label}."
            )
    return filtered, rejected


def result_supports_topic_activity(topic_label: str, text: str) -> bool:
    terms = topic_terms(topic_label)
    if active_topic_profiles(terms) and topic_expansion_matches(topic_label.lower(), "vapor intrusion", TOPIC_EXPANSIONS["vapor intrusion"]):
        return result_supports_vapor_intrusion_activity(text)
    return text_matches_topic(text, terms)


def result_supports_vapor_intrusion_activity(text: str) -> bool:
    lower = text.lower()
    generic_scope_only = any(
        term in lower
        for term in [
            "general emergency technical-assistance capability",
            "self-guided site assessment",
            "survey tool",
            "fillable pdf",
            "on their own time",
            "what type of things to look out for",
            "key messages",
            "technical assistance during emergency or time-critical responses",
            "work plan for year four",
            "conduct phas or hcs on existing",
            "all npl sites also have staff assigned",
            "staff assigned who provide ongoing site monitoring",
            "listed in the work plan",
            "uses them to learn, grow",
            "common across the nation",
        ]
    )
    generic_scope_only = generic_scope_only or bool(
        re.search(
            r"\b(?:include|includes|including|such as|look out for|outline)\b.{0,160}\bvapor intrusion\b",
            lower,
            re.IGNORECASE,
        )
    )
    explicit_pathway = any(
        term in lower
        for term in [
            "vapor intrusion",
            "vapour intrusion",
            "soil vapor",
            "soil gas",
            "sub-slab",
            "sub slab",
        ]
    )
    concrete_activity = any(
        term in lower
        for term in [
            "site-specific",
            "health consultation",
            "technical assistance",
            "technical assist",
            "review",
            "reviewed",
            "assessment",
            "assess",
            "sampling",
            "investigation",
            "mitigation",
            "evaluate",
            "evaluated",
            "recommend",
            "recommended",
            "comments",
            "meeting",
            "workgroup",
            "work group",
            "provided health guidance",
            "responding to",
            "exposure evaluation",
        ]
    )
    planned_or_completed_work = any(
        term in lower
        for term in [
            "completed",
            "initiated",
            "provided",
            "participated",
            "conducted",
            "reviewed",
            "planned",
            "proposed",
            "work plan",
            "projected",
        ]
    )
    if explicit_pathway:
        return concrete_activity and planned_or_completed_work and not generic_scope_only

    if generic_scope_only:
        return False

    indoor_or_air_pathway = any(
        term in lower
        for term in [
            "indoor air",
            "air sampling",
            "air sample",
            "air data",
        ]
    )
    vapor_source_pathway = any(
        term in lower
        for term in [
            "groundwater plume",
            "contaminant plume",
            "soil gas",
            "soil vapor",
            "subsurface",
            "sub-slab",
            "sub slab",
            "dry cleaner",
            "dry-cleaner",
            "former cleaner",
            "former cleaners",
            "former dry cleaner",
            "vapor pathway",
            "vapour pathway",
        ]
    )
    contaminant_context = any(
        term in lower
        for term in [
            "volatile organic",
            "voc",
            "vocs",
            "tce",
            "pce",
            "trichloro",
            "tetrachloro",
            "chlorinated",
            "dry cleaner",
            "dry-cleaner",
            "benzene",
            "naphthalene",
        ]
    )
    activity_context = any(
        term in lower
        for term in [
            "review",
            "reviewed",
            "assessment",
            "assess",
            "consultation",
            "technical assistance",
            "technical assist",
            "sampling",
            "investigation",
            "mitigation",
            "evaluate",
            "evaluated",
            "comments",
            "meeting",
            "workgroup",
            "work group",
        ]
    )
    generic_education = any(
        term in lower
        for term in [
            "social media",
            "public awareness",
            "education campaign",
            "topics such as indoor air quality",
        ]
    )
    return (
        indoor_or_air_pathway
        and vapor_source_pathway
        and contaminant_context
        and activity_context
        and planned_or_completed_work
        and not generic_education
        and not generic_scope_only
    )


def evidence_is_planned_or_considered_only(results: list[SearchResult], topic_label: str) -> bool:
    if not results:
        return False
    planned_patterns = [
        r"\bwill consider\b",
        r"\bmay consider\b",
        r"\bplans? to\b",
        r"\bplanned\b",
        r"\bproposed\b",
        r"\bexpects? to\b",
        r"\bintends? to\b",
        r"\bupcoming\b",
        r"\bfuture\b",
    ]
    completed_patterns = [
        r"\bconducted\b",
        r"\bcompleted\b",
        r"\bhosted\b",
        r"\bheld\b",
        r"\bparticipated\b",
        r"\bprovided\b",
        r"\bscreened\b",
        r"\btested\b",
        r"\bcollected\b",
        r"\breported\b",
    ]
    topic_values = topic_terms(topic_label) or [topic_label]
    topic_values = [normalize_match_text(value) for value in topic_values if value]
    topic_window_has_planned = False
    for result in results:
        text = normalize_match_text(result.text)
        if not any(topic_value and topic_value in text for topic_value in topic_values):
            continue
        topic_window_has_planned = topic_window_has_planned or any(
            re.search(pattern, text, re.IGNORECASE) for pattern in planned_patterns
        )
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in completed_patterns):
            return False
    return topic_window_has_planned


def extracted_text_is_unreadable(text: str) -> bool:
    if not text.strip():
        return True
    slash_codes = len(re.findall(r"/(?:i255|\d+)", text))
    letters = len(re.findall(r"[A-Za-z]", text))
    words = len(re.findall(r"\b[A-Za-z]{3,}\b", text))
    return slash_codes > 80 and (letters < 80 or words < 20)


def topic_matching_method(terms: list[str], dynamic_profile: DynamicTopicProfile | None = None) -> str:
    if dynamic_profile and dynamic_profile.source == "llm":
        return "dynamic LLM topic profile plus exhaustive keyword/profile scan"
    if dynamic_profile:
        return "fallback topic terms plus exhaustive keyword/profile scan"
    if active_topic_profiles(terms):
        return "topic profile plus exact keyword scan"
    return "exact keyword scan"


def display_topic_label(topic_label: str, dynamic_profile: DynamicTopicProfile | None = None) -> str:
    if dynamic_profile and dynamic_profile.topic_label:
        return dynamic_profile.topic_label
    return topic_label


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    seen = set()
    unique = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def detect_categories(text: str) -> list[str]:
    lower = text.lower()
    found = []
    for category, terms in CATEGORY_TERMS.items():
        if any(term in lower for term in terms):
            found.append(category)
    return found


def is_people_reached_question(question: str) -> bool:
    lower = question.lower()
    return mentions_people_reached_intent(lower) or any(
        phrase in lower
        for phrase in [
            "people reached",
            "number of people",
            "people educated",
            "estimated attendance",
            "visitors",
            "participants",
            "attendees",
            "final apr table",
            "apr table",
        ]
    )


def mentions_people_reached_intent(lower_question: str) -> bool:
    return "people" in lower_question and "reach" in lower_question


def extract_reach_facts(results: list["SearchResult"]) -> list[dict]:
    facts = []
    seen = set()
    for result in results:
        text = clean_page_text(result.text)
        for pattern in REACH_FACT_PATTERNS:
            for match in pattern.finditer(text):
                sentence = sentence_around(text, match.start(), match.end())
                key = (result.source_file, result.page, sentence.lower())
                if key in seen:
                    continue
                facts.append(
                    {
                        "result": result,
                        "text": (
                            "Reach-related value explicitly stated in the APR: "
                            f"{sentence}"
                        ),
                    }
                )
                seen.add(key)
    return facts


@dataclass
class SearchResult:
    state: str
    source_file: str
    page: int
    text: str
    score: float
    categories: list[str]
    evidence_type: str = "pdf_text"

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "source_file": self.source_file,
            "page": self.page,
            "snippet": compact_text(self.text),
            "score": round(self.score, 4),
            "categories": self.categories,
            "evidence_type": self.evidence_type,
        }


@dataclass(frozen=True)
class QueryIntent:
    route: str
    requested_years: tuple[str, ...] = ()
    wants_states: bool = False
    wants_files: bool = False
    wants_full_names: bool = False


class AprIndex:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.payload: dict = {}
        self.docs: list[dict] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_freq: Counter[str] = Counter()
        self.avg_len = 1.0
        self.states: list[str] = []
        self.source_files: list[str] = []
        self.file_count = 0
        self.state_to_files: dict[str, list[str]] = {}
        self.available_years: list[str] = []
        self.file_to_years: dict[str, list[str]] = {}
        self.year_to_files: dict[str, list[str]] = {}
        self.year_to_states: dict[str, list[str]] = {}
        self.doc_indices_by_state: dict[str, set[int]] = {}
        self.vector_index = VectorSearchIndex()
        self.vector_backend = "not_loaded"
        self.vector_embedding_provider = ""
        self.vector_embedding_model = ""
        self.load()

    def load(self) -> None:
        if not self.index_path.exists():
            self.payload = {}
            self.docs = []
            self.doc_tokens = []
            self.doc_freq = Counter()
            self.avg_len = 1.0
            self.states = []
            self.source_files = []
            self.file_count = 0
            self.state_to_files = {}
            self.available_years = []
            self.file_to_years = {}
            self.year_to_files = {}
            self.year_to_states = {}
            self.doc_indices_by_state = {}
            self.vector_index = VectorSearchIndex()
            self.vector_backend = self.vector_index.backend
            self.vector_embedding_provider = self.vector_index.embedding_provider
            self.vector_embedding_model = self.vector_index.embedding_model
            return

        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.payload = payload
        self.docs = payload.get("documents", [])
        self.doc_tokens = [tokenize(doc.get("text", "")) for doc in self.docs]
        self.doc_freq = Counter()
        for tokens in self.doc_tokens:
            self.doc_freq.update(set(tokens))
        self.avg_len = sum(len(tokens) for tokens in self.doc_tokens) / max(len(self.doc_tokens), 1)
        self.states = sorted({doc.get("state", "UNK") for doc in self.docs})
        self.source_files = sorted({doc.get("source_file", "") for doc in self.docs if doc.get("source_file")})
        self.file_count = int(payload.get("file_count") or len(self.source_files))
        self.state_to_files = {}
        source_to_state: dict[str, str] = {}
        self.doc_indices_by_state = {}
        for doc_index, doc in enumerate(self.docs):
            state = doc.get("state", "UNK")
            source_file = doc.get("source_file", "")
            self.doc_indices_by_state.setdefault(state, set()).add(doc_index)
            if not source_file:
                continue
            source_to_state.setdefault(source_file, state)
            self.state_to_files.setdefault(state, [])
            if source_file not in self.state_to_files[state]:
                self.state_to_files[state].append(source_file)
        self.file_to_years = {
            source_file: detect_years(source_file)
            for source_file in self.source_files
        }
        self.year_to_files = {}
        self.year_to_states = {}
        for source_file, years in self.file_to_years.items():
            state = source_to_state.get(source_file, infer_state_from_name(source_file))
            for year in years:
                self.year_to_files.setdefault(year, [])
                if source_file not in self.year_to_files[year]:
                    self.year_to_files[year].append(source_file)
                self.year_to_states.setdefault(year, [])
                if state not in self.year_to_states[year]:
                    self.year_to_states[year].append(state)
        self.available_years = sorted(self.year_to_files)
        for year in self.year_to_files:
            self.year_to_files[year].sort()
            self.year_to_states[year].sort()
        self.vector_index = VectorSearchIndex()
        self.vector_index.build(
            (doc.get("text", "") for doc in self.docs),
            cache_path=self.index_path.with_name("embedding_cache.json"),
        )
        self.vector_backend = self.vector_index.backend
        self.vector_embedding_provider = self.vector_index.embedding_provider
        self.vector_embedding_model = self.vector_index.embedding_model

    def search(self, query: str, states: list[str] | None = None, limit: int = 8) -> list[SearchResult]:
        if not self.docs:
            return []

        query_tokens = query_tokens_for_search(query)
        if not query_tokens and not query.strip():
            return []

        state_filter = set(states or [])
        n_docs = len(self.docs)
        bm25_scores: dict[int, float] = {}
        k1 = 1.5
        b = 0.75
        allowed_indices: set[int] | None = None
        if state_filter:
            allowed_indices = set()
            for state in state_filter:
                allowed_indices.update(self.doc_indices_by_state.get(state, set()))

        for doc_index, (doc, tokens) in enumerate(zip(self.docs, self.doc_tokens)):
            if state_filter and doc.get("state") not in state_filter:
                continue
            counts = Counter(tokens)
            doc_len = len(tokens) or 1
            score = 0.0
            for token in query_tokens:
                tf = counts.get(token, 0)
                if not tf:
                    continue
                df = self.doc_freq.get(token, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1 - b + b * doc_len / self.avg_len)
                score += idf * (tf * (k1 + 1)) / denom

            phrase_bonus = self._phrase_bonus(query, doc.get("text", ""))
            score += phrase_bonus
            if score > 0:
                bm25_scores[doc_index] = score

        vector_limit = min(len(self.docs), max(limit * 5, 40))
        vector_scores = {
            doc_index: score
            for doc_index, score in self.vector_index.search(query, allowed_indices=allowed_indices, limit=vector_limit)
            if score > 0
        }

        max_bm25 = max(bm25_scores.values(), default=0.0)
        combined_scores: dict[int, float] = {}
        for doc_index, score in bm25_scores.items():
            combined_scores[doc_index] = combined_scores.get(doc_index, 0.0) + (
                0.60 * (score / max_bm25 if max_bm25 else 0.0)
            )
        for doc_index, score in vector_scores.items():
            combined_scores[doc_index] = combined_scores.get(doc_index, 0.0) + 0.40 * score

        ranked = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)
        return [self._doc_to_result(self.docs[doc_index], score=score) for doc_index, score in ranked[:limit]]

    def find_page(self, source_file: str, page: int) -> SearchResult | None:
        for doc in self.docs:
            if doc.get("source_file") == source_file and int(doc.get("page", 0)) == page:
                return self._doc_to_result(doc, score=0.0)
        return None

    def scan_topic(
        self,
        topic: str,
        states: list[str] | None = None,
        max_per_state: int = 2,
        dynamic_profile: DynamicTopicProfile | None = None,
    ) -> dict[str, list[SearchResult]]:
        terms = topic_terms(topic)
        if dynamic_profile:
            terms = unique_preserve_order([*terms, *dynamic_profile.all_match_terms])
        if not terms:
            return {}

        state_filter = set(states or [])
        grouped_candidates: dict[str, list[SearchResult]] = {}
        seen_pages: set[tuple[str, str, int]] = set()
        for doc in self.docs:
            state = doc.get("state", "UNK")
            if state_filter and state not in state_filter:
                continue
            text = doc.get("text", "")
            topic_match = text_matches_topic(text, terms)
            dynamic_match = (
                text_matches_dynamic_topic_profile(text, dynamic_profile)
                if dynamic_profile
                else False
            )
            if not topic_match and not dynamic_match:
                continue

            source_file = doc.get("source_file", "")
            page = int(doc.get("page", 0))
            key = (state, source_file, page)
            if key in seen_pages:
                continue
            seen_pages.add(key)
            score = topic_candidate_score(text, terms, dynamic_profile)
            grouped_candidates.setdefault(state, []).append(self._doc_to_result(doc, score=score))

        grouped: dict[str, list[SearchResult]] = {}
        for state, results in grouped_candidates.items():
            ranked = sorted(results, key=lambda result: result.score, reverse=True)
            grouped[state] = ranked[:max_per_state]
        return dict(sorted(grouped.items()))

    def scan_reach_facts(self, states: list[str] | None = None, max_facts: int = 8) -> list[dict]:
        state_filter = set(states or [])
        page_results = [
            self._doc_to_result(doc, score=0.0)
            for doc in self.docs
            if not state_filter or doc.get("state") in state_filter
        ]
        return extract_reach_facts(page_results)[:max_facts]

    @staticmethod
    def _doc_to_result(doc: dict, score: float) -> SearchResult:
        text = doc.get("text", "")
        return SearchResult(
            state=doc.get("state", "UNK"),
            source_file=doc.get("source_file", ""),
            page=int(doc.get("page", 0)),
            text=text,
            score=score,
            categories=detect_categories(text),
            evidence_type=doc.get("evidence_type", "pdf_text"),
        )

    @staticmethod
    def _phrase_bonus(query: str, text: str) -> float:
        lower_query = query.lower()
        lower_text = text.lower()
        bonus = 0.0
        for category, terms in CATEGORY_TERMS.items():
            if category.lower() in lower_query or any(term in lower_query for term in terms):
                if any(term in lower_text for term in terms):
                    bonus += 2.0
        quoted = re.findall(r'"([^"]+)"', query)
        for phrase in quoted:
            if phrase.lower() in lower_text:
                bonus += 3.0
        return bonus


def build_answer(question: str, index: AprIndex, states: list[str] | None = None) -> dict:
    requested_states = states or detect_states(question, index.states)
    intent = classify_query_intent(question, requested_states)
    if intent.route == "state_year_coverage":
        return build_state_year_coverage_answer(index, intent)
    if intent.route == "catalog":
        return build_catalog_answer(question, index, intent)
    if intent.route == "cross_state_summary":
        return build_cross_state_summary_answer(question, index)
    if intent.route == "topic_document_listing":
        return build_topic_document_listing_answer(question, index)
    if is_cross_state_scan_question(question, requested_states):
        return build_cross_state_summary_answer(question, index)

    results = index.search(question, requested_states, limit=CHAT_RETRIEVAL_LIMIT)
    if not results:
        return {
            "answer": "not found",
            "states": requested_states,
            "citations": [],
            "results": [],
            "answer_mode": "not_found",
        }

    selected_results = results[:CHAT_EVIDENCE_LIMIT]
    if should_use_single_state_apr_report_template(question, requested_states):
        selected_results = expand_single_state_report_evidence(index, requested_states[0], selected_results)
    reach_facts = []
    if is_people_reached_question(question):
        reach_facts = (
            index.scan_reach_facts(requested_states)
            if requested_states
            else extract_reach_facts(results)
        )
    for fact in reach_facts:
        fact_result = fact["result"]
        if not any(
            result.source_file == fact_result.source_file
            and result.page == fact_result.page
            and result.text == fact_result.text
            for result in results
        ):
            results.append(fact_result)
        if not any(
            result.source_file == fact_result.source_file
            and result.page == fact_result.page
            and result.text == fact_result.text
            for result in selected_results
        ):
            selected_results = (selected_results + [fact_result])[:CHAT_EVIDENCE_LIMIT]

    evidence = [
        {
            "state": fact["result"].state,
            "source_file": fact["result"].source_file,
            "page": fact["result"].page,
            "evidence_type": fact["result"].evidence_type,
            "text": fact["text"],
        }
        for fact in reach_facts[:4]
    ]
    evidence.extend(
        [
            {
                "state": result.state,
                "source_file": result.source_file,
                "page": result.page,
                "evidence_type": result.evidence_type,
                "text": clean_page_text(result.text),
            }
            for result in selected_results
        ]
    )

    citations = [
        {
            "state": result.state,
            "source_file": result.source_file,
            "page": result.page,
            "snippet": compact_text(clean_page_text(result.text), 320),
            "evidence_type": result.evidence_type,
        }
        for result in selected_results
    ]
    for fact in reach_facts[:4]:
        result = fact["result"]
        existing = next(
            (
                citation
                for citation in citations
                if citation["source_file"] == result.source_file and citation["page"] == result.page
            ),
            None,
        )
        if existing:
            existing["snippet"] = compact_text(fact["text"], 320)
            citations.remove(existing)
            citations.insert(0, existing)
            continue
        citations.insert(
            0,
            {
                "state": result.state,
                "source_file": result.source_file,
                "page": result.page,
                "snippet": compact_text(fact["text"], 320),
                "evidence_type": result.evidence_type,
            },
        )

    answer_mode = "local"
    try:
        if llm_is_configured():
            llm_question = apply_single_state_apr_report_template(question, requested_states)
            answer = generate_analyst_answer(llm_question, evidence)
            answer_mode = "llm"
        else:
            answer = build_local_answer(results)
    except Exception as exc:
        answer = (
            build_local_answer(results)
            + f"\n\nNote: I used the local fallback answer because the LLM call failed: {exc}"
        )
        answer_mode = "local_fallback"

    citations = add_answer_citations(answer, citations, index)
    return {
        "answer": answer,
        "states": requested_states,
        "citations": citations,
        "results": [result.to_dict() for result in results],
        "answer_mode": answer_mode,
    }


def apply_single_state_apr_report_template(question: str, requested_states: list[str]) -> str:
    if not should_use_single_state_apr_report_template(question, requested_states):
        return question

    state = requested_states[0]
    state_name = CODE_TO_STATE_NAME.get(state, state)
    return f"""{question}

Use the following output template exactly. Do not show your step-by-step process or internal evaluation. Only show the final findings.

# {state_name} ({state}) - APPLETREE Annual Performance Report Findings

## Summary of Activities by Category

### 1. Health Education Activities (HEAT)
- Report only explicitly stated HEAT activities, counts, or descriptions.
- Include citations after each factual statement using [SOURCE_FILE, page X].
- If missing, write: not found.

### 2. Technical Assistance (TA)
- Report only explicitly stated TA activities, counts, or descriptions.
- Include citations after each factual statement using [SOURCE_FILE, page X].
- If missing, write: not found.

### 3. soilSHOP Events or Activities
- Report only explicitly stated soilSHOP events, counts, samples, attendance, or descriptions.
- Include citations after each factual statement using [SOURCE_FILE, page X].
- If missing, write: not found.

### 4. Health Consultations and Public Health Assessments (PHA)
- Report only explicitly stated health consultations, public health assessments, letters of health consultation, or related counts.
- Include citations after each factual statement using [SOURCE_FILE, page X].
- If missing, write: not found.

### 5. Choose Safe Places for Early Care and Education (CSPECE)
- Report only explicitly stated CSPECE activities, counts, technical assistance, products, or partnerships.
- Include citations after each factual statement using [SOURCE_FILE, page X].
- If missing, write: not found.

---

## Number of People Reached

- Extract only explicit people reached, attendance, visitors, participants, attendees, or people educated values.
- Do not infer or estimate.
- If no explicit value is found, write: 0.
- Explain briefly which value was used and where it came from.
- Include citations using [SOURCE_FILE, page X].

**Total explicit people reached:** {{value or 0}}

---

## Other Activities Described

- List other explicit activities not already captured above.
- Prioritize explicit cross-cutting or program-development items such as success stories, community outreach events, staff training, webinars, workgroups, meetings, partnerships, program development, portals or dashboards, site visits, document reviews, public notices, fact sheets, drills, emergency responses, and named activities not already summarized under HEAT, TA, soilSHOP, PHA, or CSPECE.
- Preserve explicit counts and qualifiers, such as counts of success stories, outreach events, trainings, meetings, or hours. If a value is not a people-reached metric, say so.
- Do not replace this section with a generic list of sites unless the evidence describes those sites as separate activities not already captured in the earlier categories.
- Include citations using [SOURCE_FILE, page X].
- If missing, write: not found.

---

## Table: Extracted Values Only

| State | HEAT | TA | soilSHOP | Health consultations/PHA | CSPECE | Number of people reached | Other activities |
|---|---|---|---|---|---|---|---|
| {state} | {{explicit value or not found}} | {{explicit value or not found}} | {{explicit value or not found}} | {{explicit value or not found}} | {{explicit value or not found}} | {{explicit value or 0}} | {{explicit value or not found}} |

Rules:
- Use only the supplied PDF evidence.
- Do not infer, estimate, or use outside knowledge.
- Every factual statement must have a citation in this format: [SOURCE_FILE, page X].
- If information is missing, write "not found."
- Keep the answer in the same section order shown above.
- Keep table cells concise; put citations in the same cell as the extracted value."""


def should_use_single_state_apr_report_template(question: str, requested_states: list[str]) -> bool:
    if len(requested_states) != 1:
        return False
    lower = question.lower()
    category_hits = sum(
        1
        for term in [
            "heat",
            "health education",
            "technical assistance",
            "soilshop",
            "soil shop",
            "health consultation",
            "public health assessment",
            "pha",
            "cspece",
            "choose safe places",
            "people reached",
            "other activities",
        ]
        if term in lower
    )
    asks_for_report = bool(
        re.search(r"\b(?:report|findings|summary|summarize|table|extract|aggregate|assemble)\b", lower)
    )
    return asks_for_report and category_hits >= 3


def expand_single_state_report_evidence(
    index: AprIndex,
    state: str,
    selected_results: list[SearchResult],
    max_results: int = 28,
) -> list[SearchResult]:
    report_buckets = [
        (
            ["health education", "heat", "health education activity", "community involvement"],
            3,
        ),
        (
            ["technical assistance", "technical assist", " ta ", "tas"],
            3,
        ),
        (
            ["soilshop", "soil shop", "soil screening", "soil samples", "xrf"],
            3,
        ),
        (
            ["health consultation", "public health assessment", "letter health consultation", "pha", "lhc"],
            3,
        ),
        (
            ["choose safe places", "cspece", "csp program", "early care and education", "ece"],
            4,
        ),
        (
            [
                "people reached",
                "people educated",
                "estimated attendance",
                "attendance",
                "visitors",
                "participants",
                "attendees",
                "community members",
            ],
            3,
        ),
        (
            [
                "success story",
                "success stories",
                "community outreach",
                "training",
                "webinar",
                "workgroup",
                "meeting",
                "partnership",
                "program development",
                "portal",
                "dashboard",
                "site visit",
                "document review",
                "reviews of documents",
                "public notice",
                "fact sheet",
                "drill",
                "emergency response",
                "not included in the work plan",
                "sites worked",
                "other activities",
                "capacity building",
            ],
            8,
        ),
    ]
    results = list(selected_results)
    seen = {(result.source_file, result.page) for result in results}

    for terms, bucket_limit in report_buckets:
        bucket_matches: list[SearchResult] = []
        for doc in index.docs:
            if doc.get("state") != state:
                continue
            text = clean_page_text(str(doc.get("text", "")))
            lower = f" {text.lower()} "
            score = sum(1 for term in terms if term in lower)
            if score <= 0:
                continue
            bucket_matches.append(index._doc_to_result(doc, score=float(score)))

        bucket_matches.sort(key=lambda result: (-result.score, result.source_file, result.page))
        added = 0
        for result in bucket_matches:
            key = (result.source_file, result.page)
            if key in seen:
                continue
            seen.add(key)
            results.append(result)
            added += 1
            if added >= bucket_limit or len(results) >= max_results:
                break
        if len(results) >= max_results:
            break

    return results


def build_catalog_answer(question: str, index: AprIndex, intent: QueryIntent | None = None) -> dict:
    intent = intent or classify_query_intent(question, [])
    requested_years = list(intent.requested_years)
    available_years = index.available_years
    wants_files = intent.wants_files
    wants_full_names = intent.wants_full_names
    wants_states = intent.wants_states
    metadata_metric_answer = build_metadata_metric_answer(question, index)
    if metadata_metric_answer:
        return metadata_metric_answer
    if should_use_catalog_metadata_fallback(question, intent):
        return build_catalog_metadata_fallback_answer(question, index)

    if len(requested_years) > 1:
        return build_multi_year_catalog_answer(
            requested_years,
            index,
            wants_states=wants_states,
            wants_files=wants_files,
            wants_full_names=wants_full_names,
        )

    if requested_years:
        source_files = sorted(
            {
                source_file
                for year in requested_years
                for source_file in index.year_to_files.get(year, [])
            }
        )
        states = sorted(
            {
                state
                for year in requested_years
                for state in index.year_to_states.get(year, [])
            }
        )
        year_label = ", ".join(requested_years)
    else:
        states = index.states
        source_files = index.source_files
        year_label = ""
    file_count = len(source_files)

    if requested_years and not source_files:
        available_label = ", ".join(available_years) if available_years else "none"
        return {
            "answer": (
                f"No APR PDF documents for {year_label} are indexed.\n"
                f"Available indexed APR year(s): {available_label}."
            ),
            "states": [],
            "citations": [],
            "results": [],
            "answer_mode": "catalog",
        }

    lines = []
    if wants_states:
        suffix = f" for {year_label}" if year_label else ""
        lines.append(f"There are {len(states)} states with APR documents indexed{suffix}.")
        if wants_full_names:
            lines.append("")
            lines.append("| Abbreviation | Full state name |")
            lines.append("|---|---|")
            for state in states:
                lines.append(f"| {state} | {CODE_TO_STATE_NAME.get(state, state)} |")
        else:
            lines.append(", ".join(states))
    else:
        suffix = f" for {year_label}" if year_label else ""
        lines.append(f"There are {file_count} APR PDF documents indexed{suffix}.")

    if wants_files and not wants_states:
        lines.append("")
        lines.append("Indexed files:")
        lines.extend(format_indexed_file_line(source_file) for source_file in source_files)
    elif wants_files and wants_states:
        lines.append("")
        lines.append(f"The index contains {file_count} APR PDF documents.")

    return {
        "answer": "\n".join(lines),
        "states": states,
        "citations": pdf_metadata_citations(index, source_files, "indexed PDF inventory"),
        "results": [],
        "answer_mode": "catalog",
    }


def build_metadata_metric_answer(question: str, index: AprIndex) -> dict | None:
    lower = question.lower()
    payload = index.payload or {}
    wants_largest = bool(re.search(r"\b(?:largest|biggest|maximum|max|most|highest|greatest)\b", lower))
    wants_smallest = bool(re.search(r"\b(?:smallest|minimum|min|least|lowest|fewest)\b", lower))
    wants_ranking = wants_largest or wants_smallest
    wants_state_group = bool(re.search(r"\bstates?\b", lower))
    wants_file_group = bool(re.search(r"\b(?:files?|pdfs?|documents?|reports?)\b", lower))
    explicit_file_size_metric = bool(re.search(r"\b(?:file size|filesize|size|bytes?|mb|megabytes?)\b", lower))
    explicit_page_metric = bool(re.search(r"\bpages?\b", lower))
    explicit_chunk_metric = bool(re.search(r"\bchunks?\b", lower))
    explicit_file_count_metric = bool(
        re.search(r"\b(?:file count|number of files|how many files|reports per state|documents per state)\b", lower)
    )

    metric = ""
    unit = ""
    source: dict[str, int] = {}
    if re.search(r"\b(?:unreadable|extraction-coded|extraction coded)\b", lower):
        metric = "unreadable chunk count"
        source = payload.get("unreadable_chunk_count_by_state", {})
    elif explicit_file_size_metric or (wants_ranking and wants_file_group and not explicit_page_metric and not explicit_chunk_metric and not explicit_file_count_metric):
        metric = "file size"
        unit = "bytes"
        source = (
            payload.get("total_file_size_bytes_by_state", {})
            if wants_state_group
            else payload.get("file_size_bytes_by_file", {})
        )
    elif explicit_page_metric:
        metric = "page count"
        source = (
            payload.get("page_count_by_state", {})
            if wants_state_group
            else payload.get("page_count_by_file", {})
        )
    elif explicit_chunk_metric:
        metric = "indexed chunk count"
        source = (
            payload.get("chunk_count_by_state", {})
            if wants_state_group and not wants_file_group
            else payload.get("chunk_count_by_file", {})
        )
    elif explicit_file_count_metric:
        metric = "file count"
        source = payload.get("state_file_counts", {}) if wants_state_group else {}

    if not metric or not source:
        return None

    values = {
        str(name): int(value)
        for name, value in source.items()
        if isinstance(value, (int, float)) and int(value) >= 0
    }
    if not values:
        return None

    descending = not wants_smallest
    sorted_items = sorted(values.items(), key=lambda item: (item[1], item[0]), reverse=descending)
    if wants_ranking:
        top_value = sorted_items[0][1]
        top_items = [(name, value) for name, value in sorted_items if value == top_value]
        subject = "state" if all(re.fullmatch(r"[A-Z]{2}", name) for name, _ in top_items) else "file"
        names = ", ".join(name for name, _ in top_items)
        direction = "largest" if wants_largest else "smallest"
        answer = (
            f"The {subject}(s) with the {direction} {metric} are {names} "
            f"({format_metadata_metric_value(top_value, unit)})."
        )
    else:
        answer = f"Here are the indexed {metric} values from metadata."

    lines = [answer, "", "| Name | Value |", "|---|---:|"]
    for name, value in sorted_items[:20]:
        lines.append(f"| {name} | {format_metadata_metric_value(value, unit)} |")

    return {
        "answer": "\n".join(lines),
        "states": [name for name in values if re.fullmatch(r"[A-Z]{2}", name)],
        "citations": pdf_metadata_citations(index, [name for name, _ in sorted_items[:20]], metric),
        "results": [],
        "answer_mode": "catalog_metadata_metric",
    }


def should_use_catalog_metadata_fallback(question: str, intent: QueryIntent) -> bool:
    lower = question.lower()
    if is_simple_inventory_question(lower):
        return False
    return bool(
        re.search(
            r"\b(?:largest|biggest|smallest|maximum|minimum|max|min|most|least|fewest|"
            r"highest|lowest|greatest|average|mean|median|earliest|latest|oldest|newest|"
            r"first|last|by|per|rank|ranking|compare|comparison|which\s+states?\s+has|"
            r"which\s+states?\s+have|which\s+files?\s+has|which\s+files?\s+have)\b",
            lower,
        )
        or (
            intent.wants_states
            and re.search(r"\b(?:has|have|with)\b", lower)
            and not re.search(r"\b(?:indexed|included|available|uploaded)\b", lower)
        )
    )


def is_simple_inventory_question(lower: str) -> bool:
    if is_metadata_metric_question(lower):
        return False
    return bool(
        re.search(r"\bhow many\s+(?:states?|files?|pdfs?|documents?|reports?)\b", lower)
        or asks_for_file_listing(lower)
        or re.search(r"\b(?:list|show)\s+(?:all\s+|the\s+)?states?(?:\s+you\s+have)?\b", lower)
        or re.search(r"\b(?:what|which)\s+(?:states?|files?|pdfs?|documents?|reports?)\s+(?:are\s+)?(?:indexed|included|available|uploaded)\b", lower)
        or re.search(r"\bstate\s+abbreviations?\b|\bfull\s+(?:state\s+)?names?\b|\bstand for\b", lower)
    )


def build_catalog_metadata_fallback_answer(question: str, index: AprIndex) -> dict:
    evidence = [
        {
            "state": "metadata",
            "source_file": "manifest.json",
            "page": 1,
            "evidence_type": "metadata",
            "text": build_manifest_metadata_summary(index),
        }
    ]
    fallback = (
        "I could not answer that from the supported metadata fields. "
        "Available metadata includes file names, states, years, file counts, page counts, "
        "chunk counts, unreadable chunk counts, and file sizes."
    )
    answer_mode = "catalog_metadata_unavailable"
    if llm_is_configured():
        try:
            answer = generate_analyst_answer(
                (
                    "Answer this metadata/inventory question using only the manifest metadata. "
                    "If the requested attribute is not present in the metadata, say it is not available "
                    "and list the closest available metadata fields. Do not infer missing values.\n\n"
                    f"Question: {question}"
                ),
                evidence,
            )
            answer_mode = "catalog_metadata_llm"
        except Exception as exc:
            answer = f"{fallback}\n\nNote: metadata LLM fallback failed: {exc}"
    else:
        answer = fallback

    return {
        "answer": answer,
        "states": [],
        "citations": pdf_metadata_citations(index, index.source_files, "indexed PDF inventory"),
        "results": [],
        "answer_mode": answer_mode,
    }


def pdf_metadata_citations(index: AprIndex, subjects: Iterable[str], metric: str, limit: int = 60) -> list[dict]:
    payload = index.payload or {}
    state_to_files = payload.get("state_to_files", {}) if isinstance(payload.get("state_to_files"), dict) else {}
    file_to_state = payload.get("file_to_state", {}) if isinstance(payload.get("file_to_state"), dict) else {}
    source_files: list[str] = []

    for subject in subjects:
        value = str(subject)
        if value in index.source_files:
            candidates = [value]
        elif re.fullmatch(r"[A-Z]{2}", value):
            candidates = list(state_to_files.get(value, []))
        else:
            candidates = []
        for source_file in candidates:
            if source_file in index.source_files and source_file not in source_files:
                source_files.append(source_file)

    if not source_files:
        source_files = list(index.source_files)

    citations = []
    for source_file in source_files[:limit]:
        state = file_to_state.get(source_file, infer_state_from_name(source_file))
        citations.append(
            {
                "state": state,
                "source_file": source_file,
                "page": 1,
                "snippet": (
                    f"This indexed PDF file contributed to the repository inventory used for this answer. "
                    f"Inventory field used: {metric}."
                ),
                "evidence_type": "pdf_metadata",
            }
        )
    return citations


def build_manifest_metadata_summary(index: AprIndex) -> str:
    payload = index.payload or {}
    manifest = {key: value for key, value in payload.items() if key != "documents"}
    allowed_keys = [
        "index_version",
        "ingest_version",
        "created_at",
        "pdf_dir",
        "file_count",
        "document_count",
        "pdf_text_document_count",
        "visual_document_count",
        "evidence_type_counts",
        "states",
        "source_files",
        "file_to_state",
        "file_to_years",
        "year_to_files",
        "year_to_states",
        "state_to_files",
        "state_to_years",
        "state_file_counts",
        "file_size_bytes_by_file",
        "total_file_size_bytes_by_state",
        "page_count_by_file",
        "page_count_by_state",
        "chunk_count_by_file",
        "chunk_count_by_state",
        "unreadable_chunk_count_by_state",
    ]
    compact_manifest = {key: manifest.get(key) for key in allowed_keys if key in manifest}
    return json.dumps(compact_manifest, ensure_ascii=False, indent=2)


def is_metadata_metric_question(question: str) -> bool:
    lower = question.lower()
    return bool(
        re.search(
            r"\b(?:largest|biggest|smallest|maximum|minimum|max|min|most|least|fewest|"
            r"highest|lowest|greatest|average|mean|median|earliest|latest|oldest|newest|"
            r"first|last)\b",
            lower,
        )
        or
        re.search(
            r"\b(?:file size|filesize|size|bytes?|mb|megabytes?|pages?|chunks?|"
            r"unreadable|extraction-coded|extraction coded|file count|number of files|"
            r"reports per state|documents per state|submission date|date|response time|"
            r"duration|time|age)\b",
            lower,
        )
    )


def format_metadata_metric_value(value: int, unit: str) -> str:
    if unit == "bytes":
        mb = value / (1024 * 1024)
        return f"{mb:.2f} MB"
    return str(value)


def build_multi_year_catalog_answer(
    requested_years: list[str],
    index: AprIndex,
    wants_states: bool,
    wants_files: bool,
    wants_full_names: bool,
) -> dict:
    lines = []
    answer_states = []
    for year in requested_years:
        source_files = index.year_to_files.get(year, [])
        states = index.year_to_states.get(year, [])
        for state in states:
            if state not in answer_states:
                answer_states.append(state)

        if wants_states:
            lines.append(f"{year}: {len(states)} states with APR documents indexed.")
            if states:
                if wants_full_names:
                    state_values = ", ".join(
                        f"{state} ({CODE_TO_STATE_NAME.get(state, state)})"
                        for state in states
                    )
                else:
                    state_values = ", ".join(states)
                lines.append(f"States: {state_values}")
            continue

        lines.append(f"{year}: {len(source_files)} APR PDF documents indexed.")
        if wants_files and source_files:
            lines.extend(format_indexed_file_line(source_file) for source_file in source_files)

    missing_years = [year for year in requested_years if year not in index.year_to_files]
    if missing_years:
        available_label = ", ".join(index.available_years) if index.available_years else "none"
        lines.append(f"Available indexed APR year(s): {available_label}.")

    return {
        "answer": "\n".join(lines),
        "states": sorted(answer_states),
        "citations": pdf_metadata_citations(
            index,
            [source_file for year in requested_years for source_file in index.year_to_files.get(year, [])],
            "indexed PDF inventory",
        ),
        "results": [],
        "answer_mode": "catalog",
    }


def format_indexed_file_line(source_file: str) -> str:
    return f"- {format_indexed_file_reference(source_file)}"


def format_indexed_file_reference(source_file: str) -> str:
    return f"{source_file} [{source_file}, page 1]"


def format_indexed_file_references(source_files: Iterable[str]) -> str:
    return ", ".join(format_indexed_file_reference(source_file) for source_file in source_files)


def build_state_year_coverage_answer(index: AprIndex, intent: QueryIntent) -> dict:
    coverage: list[tuple[str, list[str], list[str]]] = []
    single_year_states: list[tuple[str, str, list[str]]] = []
    no_year_states: list[tuple[str, list[str]]] = []

    for state in index.states:
        files = sorted(index.state_to_files.get(state, []))
        years = sorted(
            {
                year
                for source_file in files
                for year in index.file_to_years.get(source_file, [])
            }
        )
        if len(years) > 1:
            coverage.append((state, years, files))
        elif len(years) == 1:
            single_year_states.append((state, years[0], files))
        else:
            no_year_states.append((state, files))

    coverage.sort(key=lambda item: (item[0], item[1]))
    answer_states = [state for state, _, _ in coverage]
    lines = [
        f"I checked metadata for all {index.file_count} indexed APR PDF documents.",
        f"{len(coverage)} states have APR reports in more than one indexed year.",
    ]

    if coverage:
        lines.append("")
        lines.append("| State | Indexed years | Indexed report files |")
        lines.append("|---|---|---|")
        for state, years, files in coverage:
            state_label = f"{state} ({CODE_TO_STATE_NAME.get(state, state)})" if intent.wants_full_names else state
            lines.append(f"| {state_label} | {', '.join(years)} | {format_indexed_file_references(files)} |")

    if single_year_states:
        lines.append("")
        lines.append("States with only one indexed report year:")
        lines.append("")
        lines.append("| State | Indexed year | Indexed report file |")
        lines.append("|---|---|---|")
        for state, year, files in single_year_states:
            state_label = f"{state} ({CODE_TO_STATE_NAME.get(state, state)})" if intent.wants_full_names else state
            lines.append(f"| {state_label} | {year} | {format_indexed_file_references(files)} |")
    if no_year_states:
        lines.append("")
        lines.append("States with indexed files where no year could be read from the filename:")
        lines.append("")
        lines.append("| State | Indexed report file |")
        lines.append("|---|---|")
        for state, files in no_year_states:
            state_label = f"{state} ({CODE_TO_STATE_NAME.get(state, state)})" if intent.wants_full_names else state
            lines.append(f"| {state_label} | {format_indexed_file_references(files)} |")

    cited_files = [
        source_file
        for _, _, files in coverage
        for source_file in files
    ]
    cited_files.extend(
        source_file
        for _, _, files in single_year_states
        for source_file in files
    )
    cited_files.extend(
        source_file
        for _, files in no_year_states
        for source_file in files
    )

    return {
        "answer": "\n".join(lines),
        "states": answer_states,
        "citations": pdf_metadata_citations(index, cited_files, "indexed report year coverage"),
        "results": [],
        "answer_mode": "state_year_coverage",
    }


def validate_topic_candidates_with_llm(
    question: str,
    topic_label: str,
    grouped: dict[str, list[SearchResult]],
    dynamic_profile: DynamicTopicProfile | None = None,
) -> tuple[dict[str, list[SearchResult]], dict[str, str], list[str]]:
    if not grouped or not llm_is_configured():
        return grouped, {}, []

    confirmed: dict[str, list[SearchResult]] = {}
    rejected: dict[str, str] = {}
    notes: list[str] = []
    state_items = list(grouped.items())
    batches = [
        state_items[index : index + CROSS_STATE_SUMMARY_BATCH_SIZE]
        for index in range(0, len(state_items), CROSS_STATE_SUMMARY_BATCH_SIZE)
    ]
    requires_reported_or_completed = bool(
        re.search(r"\b(?:reported|completed|conducted|held|hosted|performed|during the reporting period)\b", question, re.IGNORECASE)
    )
    readable_topic = display_topic_label(topic_label, dynamic_profile)

    for batch in batches:
        batch_states = [state for state, _ in batch]
        evidence = [
            {
                "state": result.state,
                "source_file": result.source_file,
                "page": result.page,
                "evidence_type": result.evidence_type,
                "text": clean_page_text(result.text),
            }
            for _, state_results in batch
            for result in state_results[:CROSS_STATE_VALIDATION_EVIDENCE_PER_STATE]
        ]
        validation_question = (
            f"Validate whether each listed state has supporting APR evidence for activities related to "
            f"{topic_label}. Candidate states: {', '.join(batch_states)}.\n"
            "Return only JSON with this shape: "
            '{"states":[{"state":"ST","supported":true,"reason":"short reason"}]}.\n'
            "Mark supported=true only when the evidence describes a state activity, action, review, "
            "assessment, consultation, sampling, meeting, investigation, mitigation, or planned work "
            f"directly related to {topic_label}. "
            + (
                "Because the user asked for reported/completed activity, mark supported=false when the evidence only says the state will consider, may consider, plans to, expects to, intends to, or proposes future work; in the reason, explicitly say it is planned/considered only and no completed/reported activity was found. "
                if requires_reported_or_completed
                else ""
            )
            + f"Mark supported=false for generic keyword mentions, "
            "general capabilities, unrelated activities, or text saying no activity was found."
        )
        try:
            raw = generate_analyst_answer(validation_question, evidence)
            validated = parse_validation_json(raw, batch_states)
        except Exception as exc:
            notes.append(f"LLM validation failed for {', '.join(batch_states)}: {exc}")
            for state, state_results in batch:
                confirmed[state] = state_results
            continue

        for state, state_results in batch:
            decision = validated.get(state)
            if not decision:
                confirmed[state] = state_results
                continue
            if decision.get("supported"):
                confirmed[state] = state_results
            else:
                reason = str(decision.get("reason") or f"LLM validation did not find supporting {topic_label} activity evidence.").strip()
                if requires_reported_or_completed and evidence_is_planned_or_considered_only(state_results, topic_label):
                    reason = (
                        "candidate evidence describes planned/proposed/considered work only; "
                        f"no completed or reported {readable_topic} activity was found in the supplied evidence."
                    )
                rejected[state] = reason

    return confirmed, rejected, notes


def parse_validation_json(raw: str, expected_states: list[str]) -> dict[str, dict]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    payload = json.loads(text)
    items = payload.get("states", []) if isinstance(payload, dict) else []
    expected = set(expected_states)
    decisions: dict[str, dict] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        state = str(item.get("state", "")).upper()
        if state not in expected:
            continue
        decisions[state] = {
            "supported": bool(item.get("supported")),
            "reason": str(item.get("reason", "")).strip(),
        }
    return decisions


def validate_topic_files_with_llm(
    question: str,
    topic_label: str,
    file_results: dict[str, list[SearchResult]],
) -> tuple[dict[str, list[SearchResult]], dict[str, str], dict[str, str], list[str]]:
    if not file_results or not llm_is_configured():
        return file_results, {}, {}, []

    confirmed: dict[str, list[SearchResult]] = {}
    confirmed_reasons: dict[str, str] = {}
    rejected: dict[str, str] = {}
    notes: list[str] = []
    file_items = list(file_results.items())
    batches = [
        file_items[index : index + CROSS_STATE_SUMMARY_BATCH_SIZE]
        for index in range(0, len(file_items), CROSS_STATE_SUMMARY_BATCH_SIZE)
    ]

    for batch in batches:
        batch_files = [source_file for source_file, _ in batch]
        evidence = [
            {
                "source_file": result.source_file,
                "state": result.state,
                "page": result.page,
                "evidence_type": result.evidence_type,
                "text": clean_page_text(result.text),
            }
            for _, results in batch
            for result in results[:CROSS_STATE_VALIDATION_EVIDENCE_PER_STATE]
        ]
        validation_question = (
            f"Validate whether each listed APR report file has supporting evidence for this user question: {question}\n"
            f"Topic label: {topic_label}. Candidate files: {', '.join(batch_files)}.\n"
            "Return only JSON with this shape: "
            '{"files":[{"source_file":"name.pdf","supported":true,"reason":"short reason"}]}.\n'
            "Mark supported=true only when the evidence directly mentions, discusses, uses, references, "
            "or reports the requested topic in that file. Mark supported=false for broad related concepts, "
            "generic activity text, unrelated mentions, or evidence that does not actually support the user's wording."
        )
        try:
            raw = generate_analyst_answer(validation_question, evidence)
            validated = parse_file_validation_json(raw, batch_files)
        except Exception as exc:
            notes.append(f"LLM file validation failed for {', '.join(batch_files)}: {exc}")
            for source_file, results in batch:
                confirmed[source_file] = results
            continue

        for source_file, results in batch:
            decision = validated.get(source_file)
            if not decision:
                confirmed[source_file] = results
                continue
            if decision.get("supported"):
                confirmed[source_file] = results
                confirmed_reasons[source_file] = str(decision.get("reason") or "").strip()
            else:
                rejected[source_file] = str(
                    decision.get("reason") or f"LLM validation did not find supporting {topic_label} evidence."
                ).strip()
    return confirmed, confirmed_reasons, rejected, notes


def parse_file_validation_json(raw: str, expected_files: list[str]) -> dict[str, dict]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    payload = json.loads(text)
    items = payload.get("files", []) if isinstance(payload, dict) else []
    expected_by_lower = {source_file.lower(): source_file for source_file in expected_files}
    decisions: dict[str, dict] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        source_file_raw = str(item.get("source_file", "")).strip()
        source_file = expected_by_lower.get(source_file_raw.lower())
        if not source_file:
            continue
        decisions[source_file] = {
            "supported": bool(item.get("supported")),
            "reason": str(item.get("reason", "")).strip(),
        }
    return decisions


def build_readable_match_reason(
    source_file: str,
    results: list[SearchResult],
    topic_label: str,
    dynamic_profile: DynamicTopicProfile | None = None,
) -> str:
    terms = unique_preserve_order(
        [
            *topic_terms(topic_label),
            *(dynamic_profile.all_match_terms if dynamic_profile else []),
        ]
    )
    scored_sentences: list[tuple[float, str]] = []
    for result in results:
        text = clean_page_text(result.text)
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        for sentence in sentences:
            sentence = compact_text(sentence.strip(), 260)
            if not sentence:
                continue
            score = topic_candidate_score(sentence, terms, dynamic_profile)
            if score > 0:
                scored_sentences.append((score, sentence))
    if scored_sentences:
        best = sorted(scored_sentences, key=lambda item: item[0], reverse=True)[0][1]
        return best
    if results:
        return f"{source_file} contains candidate evidence related to {display_topic_label(topic_label, dynamic_profile)} on the cited page(s)."
    return f"{source_file} matched the requested topic."


def build_topic_document_listing_answer(question: str, index: AprIndex) -> dict:
    topic = extract_cross_state_topic(question)
    dynamic_profile = build_dynamic_topic_profile(question, topic)
    topic_label = display_topic_label(topic or "the requested topic", dynamic_profile)
    candidate_grouped = index.scan_topic(
        topic,
        max_per_state=CROSS_STATE_CANDIDATE_EVIDENCE_PER_STATE,
        dynamic_profile=dynamic_profile,
    )
    if not candidate_grouped:
        return {
            "answer": (
                f"I searched all {index.file_count} indexed APR files and found no reports with "
                f"supporting indexed evidence for {topic_label}."
            ),
            "states": [],
            "citations": [],
            "results": [],
            "answer_mode": "topic_document_listing",
        }

    file_results: dict[str, list[SearchResult]] = {}
    for state_results in candidate_grouped.values():
        for result in state_results:
            file_results.setdefault(result.source_file, []).append(result)
    file_results, confirmed_reasons, rejected_files, validation_notes = validate_topic_files_with_llm(
        question,
        topic_label,
        file_results,
    )

    ranked_files = sorted(
        file_results.items(),
        key=lambda item: max((result.score for result in item[1]), default=0.0),
        reverse=True,
    )
    citations = []
    citation_seen = set()
    flat_results: list[SearchResult] = []
    lines = [
        f"I searched all {index.file_count} indexed APR files.",
        f"Search method: {topic_matching_method(topic_terms(topic), dynamic_profile)}.",
        f"LLM file validation: {'applied to candidate report evidence' if llm_is_configured() else 'not applied because no LLM is configured'}.",
        f"I found {topic_label} evidence in {len(ranked_files)} report file(s).",
        "",
        "| Report file | State | Evidence pages | Why it matched |",
        "|---|---|---|---|",
    ]
    if validation_notes:
        lines.insert(3, "Validation note: " + " | ".join(validation_notes))
    for source_file, results in ranked_files:
        results = sorted(results, key=lambda result: result.score, reverse=True)[:3]
        flat_results.extend(results)
        pages = ", ".join(str(result.page) for result in results)
        state = results[0].state if results else infer_state_from_name(source_file)
        reason = confirmed_reasons.get(source_file) or build_readable_match_reason(
            source_file,
            results,
            topic,
            dynamic_profile,
        )
        lines.append(f"| {source_file} | {state} | {pages} | {reason} |")
        for result in results:
            key = (result.source_file, result.page)
            if key in citation_seen:
                continue
            citations.append(
                {
                    "state": result.state,
                    "source_file": result.source_file,
                    "page": result.page,
                    "snippet": compact_text(clean_page_text(result.text), 320),
                    "evidence_type": result.evidence_type,
                }
            )
            citation_seen.add(key)

    if rejected_files:
        reason_to_files: dict[str, list[str]] = {}
        for source_file, reason in rejected_files.items():
            reason_to_files.setdefault(reason, []).append(source_file)
        lines.append("")
        lines.append("Candidate report files rejected by validation:")
        for reason, source_files in reason_to_files.items():
            lines.append(f"- **{', '.join(sorted(source_files))}** - {reason}")

    return {
        "answer": "\n".join(lines),
        "states": sorted({result.state for result in flat_results}),
        "citations": citations,
        "results": [result.to_dict() for result in flat_results],
        "answer_mode": "topic_document_listing",
    }


def build_cross_state_scan_answer(question: str, index: AprIndex) -> dict:
    topic = extract_cross_state_topic(question)
    dynamic_profile = build_dynamic_topic_profile(question, topic)
    terms = unique_preserve_order([*topic_terms(topic), *dynamic_profile.all_match_terms])
    candidate_grouped = index.scan_topic(
        topic,
        max_per_state=CROSS_STATE_CANDIDATE_EVIDENCE_PER_STATE,
        dynamic_profile=dynamic_profile,
    )
    topic_label = topic or "the requested topic"
    candidate_grouped, local_rejected_states = filter_topic_candidates_locally(
        topic_label,
        candidate_grouped,
        CROSS_STATE_VALIDATION_EVIDENCE_PER_STATE,
    )
    grouped, rejected_states, validation_notes = validate_topic_candidates_with_llm(
        question,
        topic_label,
        candidate_grouped,
        dynamic_profile,
    )
    rejected_states = {**local_rejected_states, **rejected_states}
    missing_states = [state for state in index.states if state not in grouped]
    if not grouped:
        reason_lines = build_no_evidence_reason_lines(index, missing_states, topic_label, rejected_states, dynamic_profile)
        return {
            "answer": (
                f"I searched all {index.file_count} indexed APR files and found no states with "
                f"supporting indexed evidence for {topic_label}.\n\n"
                "States without supporting indexed evidence:\n"
                + "\n".join(reason_lines)
            ),
            "states": [],
            "citations": [],
            "results": [],
            "answer_mode": "cross_state_scan",
        }

    citations = []
    citation_seen = set()
    lines = [
        f"I searched all {index.file_count} indexed APR files.",
        f"Search method: {topic_matching_method(terms, dynamic_profile)}.",
        f"LLM validation: {'applied to candidate state evidence' if llm_is_configured() else 'not applied because no LLM is configured'}.",
        f"I found {topic_label} evidence in {len(grouped)} states.",
    ]
    if validation_notes:
        lines.append("Validation note: " + " | ".join(validation_notes))
    for state, state_results in grouped.items():
        cite_parts = []
        for result in state_results:
            key = (result.source_file, result.page)
            if key not in citation_seen:
                citations.append(
                    {
                        "state": result.state,
                        "source_file": result.source_file,
                        "page": result.page,
                        "snippet": compact_text(clean_page_text(result.text), 320),
                        "evidence_type": result.evidence_type,
                    }
                )
                citation_seen.add(key)
            cite_parts.append(f"[{result.source_file}, page {result.page}]")
        lines.append(f"- **{state}** - {', '.join(cite_parts)}")

    if missing_states:
        lines.append("")
        lines.append("States without supporting indexed evidence and why:")
        lines.extend(build_no_evidence_reason_lines(index, missing_states, topic_label, rejected_states, dynamic_profile))

    flat_results = [result.to_dict() for state_results in grouped.values() for result in state_results]
    return {
        "answer": "\n".join(lines),
        "states": list(grouped.keys()),
        "citations": citations,
        "results": flat_results,
        "answer_mode": "cross_state_scan",
    }


def build_cross_state_summary_answer(question: str, index: AprIndex) -> dict:
    topic = extract_cross_state_topic(question)
    dynamic_profile = build_dynamic_topic_profile(question, topic)
    terms = unique_preserve_order([*topic_terms(topic), *dynamic_profile.all_match_terms])
    topic_label = topic or "the requested topic"
    candidate_grouped = index.scan_topic(
        topic,
        max_per_state=CROSS_STATE_CANDIDATE_EVIDENCE_PER_STATE,
        dynamic_profile=dynamic_profile,
    )
    candidate_grouped, local_rejected_states = filter_topic_candidates_locally(
        topic_label,
        candidate_grouped,
        CROSS_STATE_SUMMARY_EVIDENCE_PER_STATE,
    )
    grouped, rejected_states, validation_notes = validate_topic_candidates_with_llm(
        question,
        topic_label,
        candidate_grouped,
        dynamic_profile,
    )
    rejected_states = {**local_rejected_states, **rejected_states}
    missing_states = [state for state in index.states if state not in grouped]
    if not grouped:
        reason_lines = build_no_evidence_reason_lines(index, missing_states, topic_label, rejected_states, dynamic_profile)
        return {
            "answer": (
                f"I searched all {index.file_count} indexed APR files and found no states with "
                f"supporting indexed evidence for {topic_label}.\n\n"
                "States without supporting indexed evidence:\n"
                + "\n".join(reason_lines)
            ),
            "states": [],
            "citations": [],
            "results": [],
            "answer_mode": "cross_state_summary",
        }

    citations = []
    citation_seen = set()
    flat_results = []
    for state_results in grouped.values():
        for result in state_results:
            flat_results.append(result)
            key = (result.source_file, result.page)
            if key in citation_seen:
                continue
            citations.append(
                {
                    "state": result.state,
                    "source_file": result.source_file,
                    "page": result.page,
                    "snippet": compact_text(clean_page_text(result.text), 320),
                    "evidence_type": result.evidence_type,
                }
            )
            citation_seen.add(key)

    state_items = list(grouped.items())
    batches = [
        state_items[index : index + CROSS_STATE_SUMMARY_BATCH_SIZE]
        for index in range(0, len(state_items), CROSS_STATE_SUMMARY_BATCH_SIZE)
    ]
    lines = [
        f"I searched all {index.file_count} indexed APR files.",
        f"Search method: {topic_matching_method(terms, dynamic_profile)}.",
        f"LLM validation: {'applied to candidate state evidence' if llm_is_configured() else 'not applied because no LLM is configured'}.",
        (
            f"I found {topic_label} evidence in {len(grouped)} states and summarized it in "
            f"{len(batches)} batch(es), with up to {CROSS_STATE_SUMMARY_EVIDENCE_PER_STATE} "
            "evidence chunks per state."
        ),
        "",
    ]
    if validation_notes:
        lines.append("Validation note: " + " | ".join(validation_notes))
        lines.append("")

    for batch_number, batch in enumerate(batches, start=1):
        batch_states = [state for state, _ in batch]
        evidence = [
            {
                "state": result.state,
                "source_file": result.source_file,
                "page": result.page,
                "evidence_type": result.evidence_type,
                "text": clean_page_text(result.text),
            }
            for _, state_results in batch
            for result in state_results
        ]
        batch_question = (
            f"Summarize {topic_label} activities for these states only: "
            f"{', '.join(batch_states)}. Use one short heading per state, cite each state-specific "
            "claim, and do not discuss states outside this batch."
        )
        if llm_is_configured():
            try:
                batch_answer = generate_analyst_answer(batch_question, evidence)
            except Exception as exc:
                batch_answer = build_local_state_summary(batch, topic_label)
                batch_answer += f"\n\nNote: local fallback used for this batch because the LLM call failed: {exc}"
        else:
            batch_answer = build_local_state_summary(batch, topic_label)
        lines.append(f"Batch {batch_number}: {', '.join(batch_states)}")
        lines.append(batch_answer)
        lines.append("")

    if missing_states:
        lines.append("States without supporting indexed evidence and why:")
        lines.extend(build_no_evidence_reason_lines(index, missing_states, topic_label, rejected_states, dynamic_profile))

    answer = "\n".join(lines).strip()
    citations = add_answer_citations(answer, citations, index)
    return {
        "answer": answer,
        "states": list(grouped.keys()),
        "citations": citations,
        "results": [result.to_dict() for result in flat_results],
        "answer_mode": "cross_state_summary",
    }


def build_no_evidence_reason_lines(
    index: AprIndex,
    states: list[str],
    topic_label: str,
    rejected_states: dict[str, str] | None = None,
    dynamic_profile: DynamicTopicProfile | None = None,
) -> list[str]:
    rejected_states = rejected_states or {}
    readable_topic = display_topic_label(topic_label, dynamic_profile)
    reason_to_states: dict[str, list[str]] = {}
    for state in states:
        if state in rejected_states:
            reason = rejected_states[state]
            reason_to_states.setdefault(reason, []).append(state)
            continue
        doc_indices = index.doc_indices_by_state.get(state, set())
        if not doc_indices:
            reason_to_states.setdefault("no indexed chunks were available for this state.", []).append(state)
            continue
        unreadable = sum(
            1
            for doc_index in doc_indices
            if extracted_text_is_unreadable(index.docs[doc_index].get("text", ""))
        )
        if unreadable >= max(1, len(doc_indices) // 2):
            reason_to_states.setdefault(
                "the indexed PDF text appears mostly unreadable/extraction-coded, "
                "so this state needs OCR or vision indexing before absence of evidence can be trusted.",
                [],
            ).append(state)
            continue
        reason_to_states.setdefault(
            f"searched the indexed APR text with {topic_matching_method(topic_terms(topic_label), dynamic_profile)}, "
            f"but found no supporting {readable_topic} evidence.",
            [],
        ).append(state)

    lines = []
    for reason, reason_states in reason_to_states.items():
        state_label = ", ".join(sorted(reason_states))
        lines.append(f"- **{state_label}** - {reason}")
    return lines


def build_local_state_summary(batch: list[tuple[str, list[SearchResult]]], topic_label: str) -> str:
    lines = []
    for state, state_results in batch:
        lines.append(f"### {state}")
        for result in state_results:
            lines.append(
                f"- {compact_text(clean_page_text(result.text), 420)} "
                f"[{result.source_file}, page {result.page}]"
            )
        if not state_results:
            lines.append(f"- No supporting {topic_label} evidence was found in the indexed text.")
    return "\n".join(lines)


def build_local_answer(results: list[SearchResult]) -> str:
    by_state: dict[str, list[SearchResult]] = {}
    for result in results[:6]:
        by_state.setdefault(result.state, []).append(result)

    lines = []
    if len(by_state) == 1:
        state, state_results = next(iter(by_state.items()))
        lines.append(f"For {state}, I found the following APR evidence:")
        for result in state_results[:4]:
            lines.append(
                f"- {compact_text(clean_page_text(result.text), 280)} "
                f"[{result.source_file}, page {result.page}]"
            )
    else:
        lines.append("I found relevant APR evidence for the requested states:")
        for state, state_results in by_state.items():
            lines.append(f"\n{state}")
            for result in state_results[:3]:
                lines.append(
                    f"- {compact_text(clean_page_text(result.text), 240)} "
                    f"[{result.source_file}, page {result.page}]"
                )

    lines.append("\nReview the Evidence panel for the source snippets used to support this answer.")
    return "\n".join(lines)


def add_answer_citations(answer: str, citations: list[dict], index: AprIndex) -> list[dict]:
    seen = {(citation["source_file"], int(citation["page"])) for citation in citations}
    for source_file, pages_text in CITATION_PATTERN.findall(answer):
        for page in parse_citation_pages(pages_text):
            key = (source_file.strip(), page)
            if key in seen:
                continue
            result = index.find_page(key[0], page)
            if not result:
                continue
            citations.append(
                {
                    "state": result.state,
                    "source_file": result.source_file,
                    "page": result.page,
                    "snippet": compact_text(clean_page_text(result.text), 320),
                    "evidence_type": result.evidence_type,
                }
            )
            seen.add(key)
    return citations


def parse_citation_pages(text: str) -> list[int]:
    pages = []
    for value in re.findall(r"\d+", text):
        page = int(value)
        if page not in pages:
            pages.append(page)
    return pages
