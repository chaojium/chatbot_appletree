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
BROAD_TOPIC_STOPWORDS = STOPWORDS | {
    "activity", "activities", "apr", "aprs", "file", "files", "report",
    "reports", "reported", "reporting", "return", "received", "included",
    "indexed", "state", "states", "have", "has", "had", "having", "list",
    "mention", "mentions", "mentioned", "show", "shows", "source",
    "sources", "summaries", "summarized", "there", "these", "those",
    "year", "years",
}

STATE_PATTERN = re.compile(r"\b([A-Z]{2})\b")
STATE_CONTEXT_PATTERN = re.compile(r"\b(?:state\s+([A-Za-z]{2})|([A-Za-z]{2})\s+state)\b")
YEAR_PATTERN = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
CITATION_PATTERN = re.compile(
    r"(?<![A-Za-z])\[?([A-Z]{2}\s+[A-Z0-9][^,\]\[\n]{0,80}?\.pdf),\s*pages?\s+([0-9,\sand-]+)\]?",
    re.IGNORECASE,
)
STATE_NAME_TO_CODE = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}
STATE_CODE_TO_NAME = {code: name for name, code in STATE_NAME_TO_CODE.items()}
ALL_US_STATE_CODES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]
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
BROAD_CROSS_STATE_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\ball\s+states\b",
        r"\bwhich\s+states\b",
        r"\bwhat\s+states\b",
        r"\bstates\s+(?:that\s+)?(?:have|had|with|reported|mention|mentioned)\b",
        r"\blist\s+(?:the\s+)?states\s+(?:that\s+)?(?:have|had|with|reported|mention|mentioned)\b",
        r"\breturn\s+(?:the\s+)?states\s+(?:that\s+)?(?:have|had|with|reported|mention|mentioned)\b",
    ]
]
VAPOR_INTRUSION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bvapou?r\W+intrusion\b",
        r"\bsoil\W+vapou?r\b",
        r"\bsoil\W+gas\b",
        r"\bsub\W*slab\b",
        r"\bindoor\W+air\b",
        r"\bVI\b",
    ]
]
VAPOR_CONTEXT_PATTERN = re.compile(
    r"\b(?:vapou?r|intrusion|soil\W+gas|soil\W+vapou?r|"
    r"sub\W*slab|TCE|PCE|VOC|volatile\W+organic)\b",
    re.IGNORECASE,
)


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


def retrieve_rag_results(
    question: str,
    index: AprIndex,
    requested_states: list[str],
) -> tuple[list[SearchResult], list[SearchResult], str]:
    if is_broad_cross_state_question(question, requested_states):
        expanded_results = retrieve_state_expanded_topic_results(question, index)
        return expanded_results, expanded_results, "state_expanded_rag"

    results = index.search(question, requested_states, limit=10)
    return results, results[:8], "top_k_rag"


def build_inventory_answer(question: str, index: AprIndex) -> dict | None:
    if not is_inventory_question(question):
        return None

    years = detect_years(question)
    include_filenames = asks_for_filenames(question)
    include_full_names = asks_for_full_state_names(question)
    asks_documents = asks_for_documents(question)
    asks_missing = asks_for_missing_submissions(question)
    year = years[0] if years else None

    if year and year not in index.available_years:
        entity = "APR documents" if asks_documents else "states with APR documents"
        return {
            "answer": (
                f"There are 0 {entity} indexed for {year}.\n\n"
                f"Available APR years in this index: {', '.join(index.available_years) or 'none'}."
            ),
            "states": [],
            "citations": [],
            "results": [],
            "answer_mode": "inventory",
            "retrieval_strategy": "index_inventory",
        }

    if year:
        states = list(index.year_to_states.get(year, []))
        files = list(index.year_to_files.get(year, []))
    else:
        states = list(index.states)
        files = list(index.source_files)

    if asks_missing:
        return build_missing_submission_answer(
            indexed_states=states,
            files=files,
            index=index,
            year=year,
            include_full_names=include_full_names,
        )

    label_year = f" for {year}" if year else ""
    lines = []
    if asks_documents:
        lines.append(f"There are {len(files)} APR documents indexed{label_year}.")
    else:
        lines.append(f"There are {len(states)} states with APR documents indexed{label_year}.")

    if states:
        if include_full_names:
            lines.append("")
            lines.append("| State | Full name |")
            lines.append("|---|---|")
            for state in states:
                lines.append(f"| {state} | {STATE_CODE_TO_NAME.get(state, state)} |")
        else:
            lines.append("")
            lines.append(", ".join(states))

    if include_filenames and files:
        lines.append("")
        lines.append("Files:")
        for source_file in files:
            state = infer_state_from_name(source_file)
            if include_full_names:
                lines.append(f"- {STATE_CODE_TO_NAME.get(state, state)} ({state}) - {source_file}")
            else:
                lines.append(f"- {state} - {source_file}")

    citations = build_inventory_citations(files, index, year)
    if citations:
        lines.append("")
        lines.append("Document references:")
        for citation in citations:
            lines.append(f"- {citation['state']}: [{citation['source_file']}, page {citation['page']}]")

    return {
        "answer": "\n".join(lines),
        "states": states,
        "citations": citations,
        "results": [],
        "answer_mode": "inventory",
        "retrieval_strategy": "index_inventory",
    }


def build_inventory_citations(files: list[str], index: AprIndex, year: str | None) -> list[dict]:
    citations = []
    for source_file in files:
        page = first_indexed_page_for_file(source_file, index)
        if page is None:
            continue
        state = infer_state_from_name(source_file)
        year_text = f" for {year}" if year else ""
        citations.append(
            {
                "state": state,
                "source_file": source_file,
                "page": page,
                "snippet": (
                    f"Indexed APPLETREE APR source document{year_text}: "
                    f"{source_file}."
                ),
                "evidence_type": "document_inventory",
            }
        )
    return citations


def build_missing_submission_answer(
    indexed_states: list[str],
    files: list[str],
    index: AprIndex,
    year: str | None,
    include_full_names: bool,
) -> dict:
    submitted = set(indexed_states)
    missing_states = [state for state in ALL_US_STATE_CODES if state not in submitted]
    label_year = f" for {year}" if year else ""
    citations = build_inventory_citations(files, index, year)

    lines = [
        (
            f"{len(missing_states)} U.S. states do not have APR documents indexed"
            f"{label_year}."
        )
    ]
    lines.append(
        (
            f"This is based on comparing the 50 U.S. states against "
            f"{len(indexed_states)} indexed APR-submitting states{label_year}."
        )
    )

    if missing_states:
        lines.append("")
        if include_full_names:
            lines.append("| State | Full name |")
            lines.append("|---|---|")
            for state in missing_states:
                lines.append(f"| {state} | {STATE_CODE_TO_NAME.get(state, state)} |")
        else:
            lines.append(", ".join(missing_states))

    if citations:
        lines.append("")
        lines.append("Submitted APR document references used for the comparison:")
        for citation in citations:
            lines.append(f"- {citation['state']}: [{citation['source_file']}, page {citation['page']}]")

    return {
        "answer": "\n".join(lines),
        "states": missing_states,
        "citations": citations,
        "results": [],
        "answer_mode": "inventory",
        "retrieval_strategy": "index_inventory_missing",
    }


def first_indexed_page_for_file(source_file: str, index: AprIndex) -> int | None:
    pages = [
        int(doc.get("page", 0))
        for doc in index.docs
        if doc.get("source_file") == source_file and int(doc.get("page", 0)) > 0
    ]
    return min(pages) if pages else None


def is_inventory_question(question: str) -> bool:
    lower = question.lower()
    if not re.search(r"\b(?:apr|aprs|document|documents|file|files|report|reports|received|indexed)\b", lower):
        return False
    if re.search(r"\b(?:how many|count|number of|list|return|which|what)\b", lower):
        return bool(re.search(r"\b(?:state|states|document|documents|file|files|apr|aprs|report|reports)\b", lower))
    if re.search(r"\b(?:states?|documents?|files?|reports?)\s+(?:with|have|had)\s+apr", lower):
        return True
    return False


def asks_for_documents(question: str) -> bool:
    lower = question.lower()
    if re.search(r"\bstates?\b", lower):
        return False
    return bool(re.search(r"\b(?:document|documents|file|files|pdf|pdfs|apr|aprs|report|reports)\b", lower))


def asks_for_filenames(question: str) -> bool:
    return bool(re.search(r"\b(?:file|files|filename|filenames|document|documents|pdf|pdfs)\b", question.lower()))


def asks_for_full_state_names(question: str) -> bool:
    lower = question.lower()
    return "full name" in lower or "full names" in lower or "state name" in lower or "state names" in lower


def asks_for_missing_submissions(question: str) -> bool:
    lower = question.lower()
    return bool(
        re.search(r"\b(?:does\s*not|do\s*not|did\s*not|not|no|without|missing|unsubmitted|not\s+submitted)\b", lower)
        or "doesnot" in lower
    )


def is_broad_cross_state_question(question: str, requested_states: list[str]) -> bool:
    if requested_states:
        return False
    return any(pattern.search(question) for pattern in BROAD_CROSS_STATE_PATTERNS)


def retrieve_state_expanded_topic_results(
    question: str,
    index: AprIndex,
    per_state_limit: int = 2,
    max_total: int = 60,
) -> list[SearchResult]:
    topic = extract_broad_topic(question)
    if not topic:
        return []

    selected: list[SearchResult] = []
    seen_pages: set[tuple[str, int]] = set()
    for state in sorted(index.states):
        state_matches: list[SearchResult] = []
        for doc_index in sorted(index.doc_indices_by_state.get(state, set())):
            doc = index.docs[doc_index]
            text = doc.get("text", "")
            if not topic_matches_text(text, topic):
                continue
            state_matches.append(
                index._doc_to_result(
                    doc,
                    score=topic_match_score(question, text, topic),
                )
            )

        if not state_matches:
            state_matches = [
                result
                for result in index.search(question, [state], limit=12)
                if topic_matches_text(result.text, topic)
            ]

        state_matches.sort(key=lambda result: (-result.score, result.page, result.source_file))
        added_for_state = 0
        for result in state_matches:
            key = (result.source_file, result.page)
            if key in seen_pages:
                continue
            selected.append(result)
            seen_pages.add(key)
            added_for_state += 1
            if added_for_state >= per_state_limit or len(selected) >= max_total:
                break
        if len(selected) >= max_total:
            break

    return selected


def extract_broad_topic(question: str) -> dict[str, list[str] | str] | None:
    lower = question.lower()
    if (
        re.search(r"\bvapou?r\W+intrusion\b", lower)
        or "soil vapor" in lower
        or "soil gas" in lower
        or "indoor air" in lower
        or re.search(r"\bVI\b", question)
    ):
        return {
            "kind": "vapor_intrusion",
            "phrases": [
                "vapor intrusion",
                "vapour intrusion",
                "soil vapor",
                "soil vapour",
                "soil gas",
                "sub-slab",
                "sub slab",
                "indoor air",
            ],
            "tokens": ["vapor", "vapour", "intrusion", "soil", "gas", "indoor", "air"],
        }

    known_topics = [
        ("soilshop", ["soilshop", "soil shop"]),
        ("success_story", ["success story", "success stories"]),
        ("cspece", ["cspece", "choose safe places", "early care and education"]),
        ("heat", ["heat", "health education"]),
        ("technical_assistance", ["technical assistance", "technical assist"]),
        ("hc_pha", ["health consultation", "health consultations", "public health assessment", "public health assessments"]),
        ("people_reached", ["people reached", "people educated", "estimated attendance", "participants", "attendees", "visitors"]),
    ]
    for kind, phrases in known_topics:
        if any(phrase in lower for phrase in phrases):
            return {"kind": kind, "phrases": phrases, "tokens": tokenize(" ".join(phrases))}

    quoted_phrases = [
        phrase.strip().lower()
        for phrase in re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
        for phrase in phrase
        if phrase.strip()
    ]
    if quoted_phrases:
        return {"kind": "quoted", "phrases": quoted_phrases, "tokens": tokenize(" ".join(quoted_phrases))}

    tokens = [
        token
        for token in tokenize(question)
        if token not in BROAD_TOPIC_STOPWORDS and not re.fullmatch(r"20\d{2}", token)
    ]
    tokens = unique_preserve_order(tokens)
    if not tokens:
        return None
    return {"kind": "generic", "phrases": [], "tokens": tokens[:8]}


def topic_matches_text(text: str, topic: dict[str, list[str] | str]) -> bool:
    lower = text.lower()
    kind = str(topic.get("kind", "generic"))
    phrases = [str(phrase).lower() for phrase in topic.get("phrases", [])]
    tokens = [str(token).lower() for token in topic.get("tokens", [])]

    if kind == "vapor_intrusion":
        if re.search(r"\bvapou?r\W+intrusion\b", text, re.IGNORECASE):
            return True
        if re.search(r"\bsoil\W+(?:vapou?r|gas)\b", text, re.IGNORECASE):
            return True
        if re.search(r"\bsub\W*slab\b", text, re.IGNORECASE):
            return True
        if re.search(r"\bindoor\W+air\b", text, re.IGNORECASE) and VAPOR_CONTEXT_PATTERN.search(text):
            return True
        if re.search(r"\bVI\b", text) and VAPOR_CONTEXT_PATTERN.search(text):
            return True
        return False

    if phrases and any(phrase in lower for phrase in phrases):
        return True

    if not tokens:
        return False

    matched = sum(1 for token in tokens if re.search(rf"\b{re.escape(token)}\b", lower))
    required = 1 if len(tokens) == 1 else min(2, len(tokens))
    return matched >= required


def topic_match_score(question: str, text: str, topic: dict[str, list[str] | str]) -> float:
    lower = text.lower()
    score = 0.0
    kind = str(topic.get("kind", "generic"))
    phrases = [str(phrase).lower() for phrase in topic.get("phrases", [])]
    tokens = [str(token).lower() for token in topic.get("tokens", [])]

    if kind == "vapor_intrusion":
        for pattern in VAPOR_INTRUSION_PATTERNS:
            score += len(pattern.findall(text)) * 4.0

    for phrase in phrases:
        if phrase:
            score += lower.count(phrase) * 3.0

    text_tokens = set(tokenize(text))
    score += sum(1 for token in tokens if token in text_tokens)
    score += AprIndex._phrase_bonus(question, text)
    return score


def build_answer(question: str, index: AprIndex, states: list[str] | None = None) -> dict:
    requested_states = states or detect_states(question, index.states)
    if not requested_states:
        inventory_answer = build_inventory_answer(question, index)
        if inventory_answer:
            return inventory_answer

    results, selected_results, retrieval_strategy = retrieve_rag_results(
        question,
        index,
        requested_states,
    )
    if not results:
        return {
            "answer": "not found",
            "states": requested_states,
            "citations": [],
            "results": [],
            "answer_mode": "not_found",
            "retrieval_strategy": retrieval_strategy,
        }

    reach_facts = []
    if is_people_reached_question(question):
        reach_facts = (
            index.scan_reach_facts(requested_states)
            if requested_states
            else extract_reach_facts(results)
        )
    selected_cap = 60 if retrieval_strategy == "state_expanded_rag" else 10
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
            selected_results = (selected_results + [fact_result])[:selected_cap]

    def evidence_text(result: SearchResult) -> str:
        text = clean_page_text(result.text)
        if retrieval_strategy == "state_expanded_rag":
            return compact_text(text, 900)
        return text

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
                "text": evidence_text(result),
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
    local_max_results = 50 if retrieval_strategy == "state_expanded_rag" else 6
    local_per_state = 2 if retrieval_strategy == "state_expanded_rag" else 3
    try:
        if llm_is_configured():
            answer = generate_analyst_answer(question, evidence)
            answer_mode = "llm"
        else:
            answer = build_local_answer(
                results,
                max_results=local_max_results,
                per_state_limit=local_per_state,
            )
    except Exception as exc:
        answer = (
            build_local_answer(
                results,
                max_results=local_max_results,
                per_state_limit=local_per_state,
            )
            + f"\n\nNote: I used the local fallback answer because the LLM call failed: {exc}"
        )
        answer_mode = "local_fallback"

    citations = add_answer_citations(answer, citations, index)
    answer_states = requested_states or unique_preserve_order(
        result.state for result in selected_results
    )
    return {
        "answer": answer,
        "states": answer_states,
        "citations": citations,
        "results": [result.to_dict() for result in results],
        "answer_mode": answer_mode,
        "retrieval_strategy": retrieval_strategy,
    }


def build_local_answer(
    results: list[SearchResult],
    max_results: int = 6,
    per_state_limit: int = 3,
) -> str:
    by_state: dict[str, list[SearchResult]] = {}
    for result in results[:max_results]:
        by_state.setdefault(result.state, []).append(result)

    lines = []
    if len(by_state) == 1:
        state, state_results = next(iter(by_state.items()))
        lines.append(f"For {state}, I found the following APR evidence:")
        for result in state_results[: max(per_state_limit, 4)]:
            lines.append(
                f"- {compact_text(clean_page_text(result.text), 280)} "
                f"[{result.source_file}, page {result.page}]"
            )
    else:
        lines.append("I found relevant APR evidence for the requested states:")
        for state, state_results in by_state.items():
            lines.append(f"\n{state}")
            for result in state_results[:per_state_limit]:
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
