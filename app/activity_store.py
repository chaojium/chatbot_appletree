"""Versioned SQLite store for auditable corpus-wide APR analytics.

This module deliberately does not perform retrieval or LLM reasoning.  It stores
coverage, extracted records, and review decisions so final aggregation can remain
deterministic and reproducible.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid
from typing import Iterable

from app.config import ACTIVITY_DB_PATH, ACTIVITY_EXTRACTION_MANIFEST_PATH
from app.rag_core import extracted_text_is_unreadable, infer_state_from_name

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - ingestion already requires pypdf
    PdfReader = None


VALID_STATUSES = {"completed", "ongoing", "planned", "draft", "historical", "unknown"}
VALID_REVIEW_STATUSES = {"accepted", "ambiguous", "rejected", "needs_review"}
UNRESOLVED_PAGE_STATUSES = {"empty", "unreadable", "extraction_failed", "manual_review_required"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: Path = ACTIVITY_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize(db_path: Path = ACTIVITY_DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ingestion_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source_count INTEGER NOT NULL,
                coverage_status TEXT NOT NULL CHECK (coverage_status IN ('complete', 'partial', 'failed')),
                expected_file_count INTEGER NOT NULL,
                discovered_file_count INTEGER NOT NULL,
                opened_file_count INTEGER NOT NULL,
                indexed_file_count INTEGER NOT NULL,
                failed_file_count INTEGER NOT NULL,
                unresolved_page_count INTEGER NOT NULL,
                model_name TEXT,
                prompt_version TEXT,
                metadata_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS source_files (
                run_id TEXT NOT NULL REFERENCES ingestion_runs(run_id),
                source_file TEXT NOT NULL,
                source_path TEXT NOT NULL,
                state TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                open_status TEXT NOT NULL,
                PRIMARY KEY (run_id, source_file)
            );

            CREATE TABLE IF NOT EXISTS source_pages (
                run_id TEXT NOT NULL,
                source_file TEXT NOT NULL,
                page INTEGER NOT NULL,
                extraction_status TEXT NOT NULL,
                text_length INTEGER NOT NULL DEFAULT 0,
                evidence_types TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (run_id, source_file, page),
                FOREIGN KEY (run_id, source_file) REFERENCES source_files(run_id, source_file)
            );

            CREATE TABLE IF NOT EXISTS activity_records (
                record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES ingestion_runs(run_id),
                state TEXT NOT NULL,
                reporting_year TEXT,
                source_file TEXT NOT NULL,
                source_path TEXT NOT NULL,
                page INTEGER NOT NULL,
                chunk_id TEXT,
                activity_name TEXT NOT NULL,
                canonical_activity_id TEXT,
                category TEXT,
                status TEXT NOT NULL CHECK (status IN ('completed', 'ongoing', 'planned', 'draft', 'historical', 'unknown')),
                quote TEXT NOT NULL,
                extraction_method TEXT NOT NULL,
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                review_status TEXT NOT NULL CHECK (review_status IN ('accepted', 'ambiguous', 'rejected', 'needs_review')),
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_activity_records_query
                ON activity_records(run_id, state, reporting_year, category, status, review_status);

            CREATE TABLE IF NOT EXISTS metric_observations (
                observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES ingestion_runs(run_id),
                state TEXT NOT NULL,
                reporting_year TEXT,
                source_file TEXT NOT NULL,
                source_path TEXT NOT NULL,
                page INTEGER NOT NULL,
                measure_label TEXT NOT NULL,
                category TEXT,
                value INTEGER NOT NULL CHECK (value >= 0),
                status TEXT NOT NULL CHECK (status IN ('completed', 'ongoing', 'planned', 'draft', 'historical', 'unknown')),
                quote TEXT NOT NULL,
                extraction_method TEXT NOT NULL,
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                review_status TEXT NOT NULL CHECK (review_status IN ('accepted', 'ambiguous', 'rejected', 'needs_review')),
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_metric_observations_query
                ON metric_observations(run_id, state, reporting_year, category, status, review_status);

            CREATE TABLE IF NOT EXISTS review_queue (
                review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES ingestion_runs(run_id),
                record_kind TEXT NOT NULL CHECK (record_kind IN ('activity', 'metric', 'page')),
                record_id INTEGER,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'accepted', 'rejected')),
                decision_note TEXT,
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );
            """
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_coverage_run(
    pdf_files: Iterable[Path], documents: Iterable[dict], db_path: Path = ACTIVITY_DB_PATH
) -> dict:
    """Create an immutable run with source/page coverage derived from PDF extraction."""
    initialize(db_path)
    files = list(pdf_files)
    docs_by_page: dict[tuple[str, int], list[dict]] = {}
    for doc in documents:
        key = (str(doc.get("source_file", "")), int(doc.get("page", 0) or 0))
        if key[0] and key[1] > 0:
            docs_by_page.setdefault(key, []).append(doc)

    run_id = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    source_rows: list[dict] = []
    page_rows: list[dict] = []
    failed_files = 0
    opened_files = 0
    indexed_files = 0
    for path in files:
        state = infer_state_from_name(path.name)
        pages = sorted(page for file_name, page in docs_by_page if file_name == path.name)
        try:
            page_count = len(PdfReader(str(path)).pages) if PdfReader and path.exists() else max(pages, default=0)
            open_status = "indexed" if pages else "opened_no_text"
            opened_files += 1
            indexed_files += int(bool(pages))
        except Exception:
            page_count = max(pages, default=0)
            open_status = "open_failed"
            failed_files += 1
        source_rows.append(
            {
                "source_file": path.name,
                "source_path": str(path),
                "state": state,
                "sha256": sha256_file(path) if path.exists() else "missing",
                "file_size_bytes": path.stat().st_size if path.exists() else 0,
                "page_count": page_count,
                "open_status": open_status,
            }
        )
        for page in range(1, page_count + 1):
            page_docs = docs_by_page.get((path.name, page), [])
            text = "\n".join(str(doc.get("text", "")) for doc in page_docs)
            evidence_types = sorted({str(doc.get("evidence_type", "pdf_text")) for doc in page_docs})
            if not text.strip():
                status = "empty"
            elif extracted_text_is_unreadable(text):
                status = "unreadable"
            else:
                status = "text_extracted"
            page_rows.append(
                {"source_file": path.name, "page": page, "extraction_status": status, "text_length": len(text), "evidence_types": evidence_types}
            )

    unresolved_pages = sum(row["extraction_status"] in UNRESOLVED_PAGE_STATUSES for row in page_rows)
    coverage_status = "complete" if not failed_files and not unresolved_pages and len(files) == indexed_files else "partial"
    metadata = {"source_files": [path.name for path in files], "page_status_counts": dict(Counter(row["extraction_status"] for row in page_rows))}
    with connect(db_path) as conn:
        conn.execute(
            """INSERT INTO ingestion_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, utc_now(), len(files), coverage_status, len(files), len(files), opened_files, indexed_files, failed_files, unresolved_pages, None, None, json.dumps(metadata, sort_keys=True)),
        )
        conn.executemany(
            """INSERT INTO source_files VALUES (:run_id, :source_file, :source_path, :state, :sha256, :file_size_bytes, :page_count, :open_status)""",
            [{"run_id": run_id, **row} for row in source_rows],
        )
        conn.executemany(
            """INSERT INTO source_pages VALUES (:run_id, :source_file, :page, :extraction_status, :text_length, :evidence_types)""",
            [{"run_id": run_id, **row, "evidence_types": json.dumps(row["evidence_types"])} for row in page_rows],
        )
    write_manifest(db_path, ACTIVITY_EXTRACTION_MANIFEST_PATH)
    return get_run_summary(run_id, db_path)


def get_latest_run(db_path: Path = ACTIVITY_DB_PATH) -> dict | None:
    initialize(db_path)
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM ingestion_runs ORDER BY created_at DESC LIMIT 1").fetchone()
    return get_run_summary(str(row["run_id"]), db_path) if row else None


def get_run_summary(run_id: str, db_path: Path = ACTIVITY_DB_PATH) -> dict:
    initialize(db_path)
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM ingestion_runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            raise KeyError(f"Unknown activity extraction run: {run_id}")
        review_count = conn.execute("SELECT COUNT(*) FROM review_queue WHERE run_id = ? AND status = 'open'", (run_id,)).fetchone()[0]
        accepted_activity_count = conn.execute("SELECT COUNT(*) FROM activity_records WHERE run_id = ? AND review_status = 'accepted'", (run_id,)).fetchone()[0]
        accepted_metric_count = conn.execute("SELECT COUNT(*) FROM metric_observations WHERE run_id = ? AND review_status = 'accepted'", (run_id,)).fetchone()[0]
    result = dict(row)
    result.update({"open_review_count": review_count, "accepted_activity_count": accepted_activity_count, "accepted_metric_count": accepted_metric_count})
    return result


def write_manifest(db_path: Path = ACTIVITY_DB_PATH, manifest_path: Path = ACTIVITY_EXTRACTION_MANIFEST_PATH) -> None:
    latest = get_latest_run(db_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"latest_run": latest}, indent=2, sort_keys=True), encoding="utf-8")


def _queue_review(conn: sqlite3.Connection, run_id: str, record_kind: str, record_id: int, reason: str) -> None:
    conn.execute(
        "INSERT INTO review_queue (run_id, record_kind, record_id, reason, created_at) VALUES (?, ?, ?, ?, ?)",
        (run_id, record_kind, record_id, reason, utc_now()),
    )


def add_activity_record(record: dict, db_path: Path = ACTIVITY_DB_PATH) -> int:
    """Validate and persist one activity occurrence; ambiguous records stay out of analytics."""
    required = {"run_id", "state", "source_file", "source_path", "page", "activity_name", "status", "quote", "extraction_method", "confidence"}
    missing = sorted(key for key in required if record.get(key) in (None, ""))
    if missing:
        raise ValueError(f"Activity record missing required fields: {', '.join(missing)}")
    if record["status"] not in VALID_STATUSES:
        raise ValueError(f"Unsupported activity status: {record['status']}")
    if not 0 <= float(record["confidence"]) <= 1:
        raise ValueError("Activity confidence must be between 0 and 1")
    review_status = record.get("review_status") or ("needs_review" if float(record["confidence"]) < 0.9 else "accepted")
    if review_status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Unsupported review status: {review_status}")
    with connect(db_path) as conn:
        cursor = conn.execute(
            """INSERT INTO activity_records
            (run_id, state, reporting_year, source_file, source_path, page, chunk_id, activity_name,
             canonical_activity_id, category, status, quote, extraction_method, confidence, review_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["run_id"], record["state"], record.get("reporting_year"), record["source_file"], record["source_path"],
                int(record["page"]), record.get("chunk_id"), record["activity_name"], record.get("canonical_activity_id"),
                record.get("category"), record["status"], record["quote"], record["extraction_method"],
                float(record["confidence"]), review_status, utc_now(),
            ),
        )
        record_id = int(cursor.lastrowid)
        if review_status in {"needs_review", "ambiguous"}:
            _queue_review(conn, record["run_id"], "activity", record_id, "low confidence or extractor ambiguity")
        canonical_id = record.get("canonical_activity_id")
        if canonical_id:
            duplicates = conn.execute(
                """SELECT record_id FROM activity_records WHERE run_id = ? AND state = ?
                   AND canonical_activity_id = ? AND record_id != ? AND review_status != 'rejected'""",
                (record["run_id"], record["state"], canonical_id, record_id),
            ).fetchall()
            if duplicates:
                conn.execute("UPDATE activity_records SET review_status = 'ambiguous' WHERE record_id IN (?, ?)" , (record_id, duplicates[0][0]))
                _queue_review(conn, record["run_id"], "activity", record_id, "possible canonical duplicate")
        return record_id


def add_metric_observation(observation: dict, db_path: Path = ACTIVITY_DB_PATH) -> int:
    required = {"run_id", "state", "source_file", "source_path", "page", "measure_label", "value", "status", "quote", "extraction_method", "confidence"}
    missing = sorted(key for key in required if observation.get(key) in (None, ""))
    if missing:
        raise ValueError(f"Metric observation missing required fields: {', '.join(missing)}")
    if observation["status"] not in VALID_STATUSES or int(observation["value"]) < 0:
        raise ValueError("Metric observation has invalid status or value")
    review_status = observation.get("review_status") or ("needs_review" if float(observation["confidence"]) < 0.9 else "accepted")
    with connect(db_path) as conn:
        cursor = conn.execute(
            """INSERT INTO metric_observations
            (run_id, state, reporting_year, source_file, source_path, page, measure_label, category, value,
             status, quote, extraction_method, confidence, review_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                observation["run_id"], observation["state"], observation.get("reporting_year"), observation["source_file"],
                observation["source_path"], int(observation["page"]), observation["measure_label"], observation.get("category"),
                int(observation["value"]), observation["status"], observation["quote"], observation["extraction_method"],
                float(observation["confidence"]), review_status, utc_now(),
            ),
        )
        observation_id = int(cursor.lastrowid)
        if review_status in {"needs_review", "ambiguous"}:
            _queue_review(conn, observation["run_id"], "metric", observation_id, "low confidence or extractor ambiguity")
        return observation_id


def list_open_review_items(run_id: str, db_path: Path = ACTIVITY_DB_PATH) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM review_queue WHERE run_id = ? AND status = 'open' ORDER BY review_id", (run_id,)).fetchall()
    return [dict(row) for row in rows]


def resolve_review_item(review_id: int, decision: str, note: str = "", db_path: Path = ACTIVITY_DB_PATH) -> None:
    if decision not in {"accepted", "rejected"}:
        raise ValueError("Review decision must be accepted or rejected")
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM review_queue WHERE review_id = ? AND status = 'open'", (review_id,)).fetchone()
        if not row:
            raise KeyError(f"Open review item {review_id} was not found")
        table = "activity_records" if row["record_kind"] == "activity" else "metric_observations"
        if row["record_kind"] in {"activity", "metric"} and row["record_id"]:
            conn.execute(f"UPDATE {table} SET review_status = ? WHERE {table[:-1]}_id = ?", (decision, row["record_id"]))
        conn.execute("UPDATE review_queue SET status = ?, decision_note = ?, resolved_at = ? WHERE review_id = ?", (decision, note, utc_now(), review_id))


def states_with_exactly_n_completed_activities(
    run_id: str, count: int, category: str | None = None, reporting_year: str | None = None,
    db_path: Path = ACTIVITY_DB_PATH,
) -> list[dict]:
    """Deterministic aggregation over accepted canonical records only."""
    if count < 0:
        raise ValueError("Count must not be negative")
    clauses = ["run_id = ?", "status = 'completed'", "review_status = 'accepted'", "canonical_activity_id IS NOT NULL"]
    parameters: list[object] = [run_id]
    if category:
        clauses.append("category = ?")
        parameters.append(category)
    if reporting_year:
        clauses.append("reporting_year = ?")
        parameters.append(reporting_year)
    where = " AND ".join(clauses)
    with connect(db_path) as conn:
        rows = conn.execute(
            f"""SELECT state, COUNT(DISTINCT canonical_activity_id) AS activity_count
                 FROM activity_records WHERE {where}
                 GROUP BY state HAVING COUNT(DISTINCT canonical_activity_id) = ?
                 ORDER BY state""",
            [*parameters, count],
        ).fetchall()
    return [dict(row) for row in rows]


def queue_page_review(run_id: str, source_file: str, page: int, reason: str, db_path: Path = ACTIVITY_DB_PATH) -> None:
    with connect(db_path) as conn:
        _queue_review(conn, run_id, "page", None, f"{source_file}, page {page}: {reason}")
