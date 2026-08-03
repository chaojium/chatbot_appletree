# APR RAG Analyst App

## Goal
Build a local retrieval-augmented search and chat prototype for APPLETREE Annual Performance Report PDFs. The app should answer only from extracted APR evidence and preserve state, source file, and page references.

The app has two distinct responsibilities:

- **RAG evidence discovery and explanation:** find and summarize relevant APR passages.
- **Corpus-wide analysis:** answer exhaustive count, list, comparison, ranking, and grouping questions from a complete, structured, versioned activity dataset.

Do not present evidence discovery as complete corpus-wide analysis. A statement such as "I searched all indexed files" means only that every indexed text chunk was considered by the scan; it does not prove that every activity was extracted, deduplicated, or counted.

## Stack
- Python standard-library HTTP server
- `pypdf` for PDF text extraction
- Plain HTML/CSS/JavaScript frontend
- Local JSON index under `data/`
- SQLite (preferred) or JSONL structured activity-record store under `data/` for deterministic corpus-wide analytics

## Commands
- Ingest PDFs: `python scripts/ingest_pdfs.py`
- Run app: `python app/server.py`
- Open: `http://127.0.0.1:8765`

Use the bundled Codex Python if `python` on PATH is unavailable:
`C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe`

## File and Module Map

### App Backend
- `app/server.py`: HTTP entrypoint for the local app on port `8765`. Serves the frontend and implements `/api/status`, `/api/search`, `/api/chat`, `/api/upload`, `/api/export-report`, and `/api/pdf/<filename>`.
- `app/rag_core.py`: Main retrieval, routing, and answer-building logic. This is the first file to inspect for answer quality issues, wrong routing, citation behavior, cross-state summaries, inventory questions, topic scans, and local fallback answers.
- `app/query_router.py`: Isolated ambiguity adjudication. It preserves protected deterministic routes, asks the configured LLM to classify only overlapping catalog/RAG/cross-state/report-listing questions, and sends safe low-confidence cases to general RAG.
- `app/llm_client.py`: OpenAI/Azure OpenAI/APIM client code for chat completions, embeddings, page-image descriptions, token retrieval, retry handling, `.env` loading, and removal of the disabled local `127.0.0.1:9` proxy setting.
- `app/vector_store.py`: FAISS/NumPy vector index and embedding cache logic. Uses Azure/OpenAI embeddings when configured, otherwise falls back to deterministic local hashed text vectors.
- `app/pdf_ingest.py`: PDF extraction and index writing. Extracts page text, chunks pages, merges OCR/vision page evidence, writes `data/apr_index.json`, and rebuilds `data/manifest.json`.
- `app/report_export.py`: Word report export logic for `/api/export-report`. Converts chat answers and citations into `.docx` files with an evidence appendix.
- `app/config.py`: Shared path configuration for the app, including `data/`, uploaded PDFs, and source PDF locations.

### Routing Logic In `app/rag_core.py`
- `classify_query_intent()`: Main question router. Keep inventory-only questions separate from content questions.
- `has_report_content_condition()` and `is_inventory_only_report_count_question()`: Guard against misrouting questions like "which states provided reports with vapor intrusion activities" as plain inventory.
- `is_document_topic_listing_question()`: Routes questions such as "which report mentions tox profile" to file/report topic listing instead of catalog.
- `is_document_analysis_task_question()`: Routes long analyst prompts for named states/files to document analysis rather than page-count or metadata answers.
- `build_catalog_answer()` and related metadata helpers: Answer inventory questions from metadata, such as file counts, state coverage, years, page counts, and file sizes.
- `build_cross_state_summary_answer()`: Handles broad state-by-state topic questions. It combines an exhaustive keyword/profile chunk scan with the top vector candidates selected within each state, validates candidates with the LLM, summarizes in batches, and groups no-evidence reasons.
- `build_cross_state_metric_answer()`: Handles ranked cross-state content metrics. It preserves separately reported measure labels, ranks only the requested completed measure, and returns numbered related evidence with exclusion reasons.
- `build_topic_document_listing_answer()`: Handles report/file topic listing questions and returns readable reasons for why each report matched.
- `build_answer()`: Top-level answer builder called by `server.py`; this is where route selection branches into catalog, cross-state, report listing, or normal RAG.

### Structured Analytics (Required for Global Aggregation)
- Add a dedicated activity-record module, such as `app/activity_store.py`, rather than putting SQL, extraction, and answer formatting into `rag_core.py`.
- Add an ingestion/extraction module, such as `app/activity_extract.py`, that creates one structured record per activity occurrence while preserving exact source evidence.
- Prefer `data/activity_records.sqlite3` for queryable, versioned records. If JSONL is used initially, provide deterministic code to validate, deduplicate, and aggregate it before answering.
- Add an `activity_extraction_manifest.json` or equivalent table for run-level coverage and validation status.
- Keep `data/apr_index.json` as the passage-level RAG index. It is not an activity database and must not be treated as one.

Required activity-record fields:

```text
run_id                    immutable identifier for one ingestion/extraction run
state                     normalized state code
reporting_year            explicit APR reporting year, not merely a filename guess when text provides one
source_file, source_path, page, chunk_id
activity_name             source-facing activity label
canonical_activity_id     normalized/deduplicated identity used only for deterministic counting
category                  controlled category when applicable
status                    completed, ongoing, planned, historical, unknown, etc.
quote                     exact supporting text
extraction_method         rule, OCR, vision, LLM, or manual review
confidence
review_status             accepted, ambiguous, rejected, or needs_review
created_at
```

Every aggregation must define its semantics explicitly before implementation. For example, "exactly one activity" must state whether it means one distinct `canonical_activity_id`, whether only completed activities qualify, and the reporting-year scope. Never choose these rules implicitly in an LLM prompt.

### Frontend
- `static/index.html`: Browser UI shell.
- `static/app.js`: Client-side app behavior, including search/chat calls, upload handling, evidence display, safe topic/synonym highlighting, and report export actions.
- `static/styles.css`: UI styling.

### Data Files
- `data/apr_index.json`: Runtime chunk index used by the app. Stores extracted PDF text chunks and metadata such as state, source file, page, chunk id, and evidence type. This is not the same as the old `rag_only_app/data` index.
- `data/manifest.json`: Inventory metadata derived from the indexed PDFs, including file count, state/year coverage, page counts, file sizes, chunk counts, and extraction quality indicators.
- `data/embedding_cache.json`: Cached document embeddings for vector search. Delete/rebuild only when intentionally refreshing embeddings.
- `data/uploaded_pdfs/`: PDFs uploaded through the UI.
- `data/activity_records.sqlite3` (to add): Canonical, versioned activity records used for deterministic analytical queries. Do not overwrite records from a completed run; create a new `run_id`.
- `data/activity_extraction_manifest.json` or equivalent database tables (to add): Expected/seen files, page-level extraction status, unreadable/OCR status, record-validation status, and review counts for each `run_id`.

### Scripts and Run Helpers
- `scripts/ingest_pdfs.py`: Rebuilds or refreshes the APR index from configured source PDFs and uploaded PDFs.
- `scripts/build_page_visual_index.py`: Optional OCR/vision indexing for scanned or image-heavy PDF pages. Writes visual evidence that normal ingest can merge into `apr_index.json`.
- `scripts/extract_activity_candidates.py`: Uses the configured LLM to stage schema-validated activity and metric candidates for human review; it does not calculate analytical results.
- `scripts/review_activity_records.py`: Lists and resolves human-review queue items for an extraction run.
- `run_app.cmd`: Windows helper for starting the app.
- `ingest.cmd`: Windows helper for running ingestion.

### Documentation and Diagrams
- `README.md`: User-facing setup and feature documentation.
- `AGENTS.md`: Contributor and agent guide. Keep this file updated when routing, data files, or run commands change.
- `current_app_workflow.svg`: Current workflow diagram showing source/index flow, question routing, route-specific evidence strategies, and output paths.
- `normal_rag_process.svg`: Conceptual diagram for standard top-k RAG and its limitations.
- `rag-limitations-and-routing-solutions.pptx`: Discussion deck explaining tested RAG limitations and the app's routing solution.
- `rag_only_app/`: Older/alternate prototype. Do not assume the running root app uses `rag_only_app/data`.

## Rules
- Do not mix evidence across states unless the user explicitly asks for a cross-state answer.
- Cite source PDF and page for every substantive answer.
- Return `not found` when retrieved evidence does not support an answer.
- Do not infer or invent counts; only calculate totals where the APR instruction explicitly allows it.
- Metadata answers should still point back to the related uploaded/indexed PDFs when the user expects citations; avoid citing `manifest.json` as the user-facing evidence source.
- Do not route content-conditioned report questions to inventory just because they contain words like `submitted`, `received`, `provided`, `report`, or `states`.

### Query Routing and Answering Rules
- Apply evidence-role discipline to every answer: direct qualifying evidence belongs in the main findings; related or excluded evidence receives only a concise status/reason; raw source passages stay in the Evidence panel. Do not reproduce adjacent work-plan or background text merely because retrieval returned the same page.
- Resolve bounded state scope before routing. Phrases such as "all four states," "both states," or "these states" require the matching number/set of named or UI-selected states. If the scope is absent or mismatched, return `clarification_required`; never reinterpret a bounded reference as "all indexed states." The unbounded phrase "all states" remains global.
- Route ordinary factual explanation, state-specific questions, and "what does the APR say" questions to the existing RAG/hybrid retrieval path.
- Route corpus-wide narrative questions such as "What themes occur across states?" to the cross-state summary path. Label the answer as evidence-based synthesis, not an exact count.
- Route exact counts, totals, equality/absence claims, comparisons, rankings, grouping, and distinct-count questions to structured analytics. A positive evidence-discovery request such as "list all states with vapor-intrusion activity" remains a cross-state scan and must be labeled as evidence discovery, not a complete analytical count.
- Examples that **must not** be answered by top-k retrieval, keyword scanning alone, or LLM arithmetic: "Which states have exactly one activity?", "How many completed health consultations did each state report?", and "List every state with no vapor-intrusion activity."
- For identifiable APR metric questions, a bounded LLM extraction/validation result may be returned immediately when reviewed structured records are not yet available. It must be labeled provisional and pending human review, preserve distinct measure labels/statuses/years, and retain page citations. Human review follows the provisional result; it does not suppress the initial answer.
- For annual or multi-column metric tables, validate every numeric cell against evidence that explicitly associates the number with the requested measure in the same sentence, clause, or table row. Never substitute a differently named neighboring measure from the same page, even when its value coincides in another year.
- Exact activity identity, deduplication, equality, and complete-corpus absence claims remain failure-closed until reviewed structured records and the coverage gate support them. Do not silently fall back to `cross_state_summary`.
- Implement deterministic aggregation in SQL or Python. The LLM may extract candidate records and explain results, but must not calculate the final count, select qualifying states, deduplicate activities, or determine coverage.
- For an exact answer, retrieve only the citations for the final structured records after aggregation. Include the definition, `run_id`, coverage summary, exclusions, and record-level citations in the response.

### Extraction, Coverage, and Quality Gates
- Maintain an expected source-file inventory for each ingestion run. Compare expected, discovered, successfully opened, indexed, and failed files before marking a run complete.
- Record a page-level extraction status for every page: text extracted, empty, unreadable, OCR completed, vision completed, extraction failed, or manual review required.
- Treat PDF text that is empty, mostly garbled, or extraction-coded as unresolved unless OCR/vision or manual review has produced usable evidence.
- Do not make a complete-corpus absence claim when expected files/pages are missing, failed, or unresolved. State the affected files/states and whether the answer is partial.
- Store a content checksum and file size for every source file so a later run can detect source changes and stale structured records.
- Validate every extracted record against a schema. Reject malformed values, invalid state codes, invalid page numbers, missing quotes, and unsupported status values.
- Preserve raw extraction output, validation errors, retry history, deduplication decisions, and manual-review outcomes for auditability.
- Extraction failures are failure-closed for exact analytics: retry, mark `needs_review`, and exclude from a "complete" result. Do not treat failed validation as positive evidence.

### Determinism and LLM Controls
- Use deterministic code/SQL for final aggregation, sorting, grouping, and deduplication.
- When the configured model supports it, use temperature `0` and a stable seed for record extraction and validation. Record model/deployment and prompt version in the extraction run metadata.
- Require schema-conforming JSON from LLM extraction. Strip code fences only as a parsing convenience; invalid or incomplete JSON must be retried or reviewed.
- Do not accept an LLM validation failure, timeout, or missing decision as confirmation of a candidate. This failure-open behavior is acceptable only for clearly labeled best-effort summaries, never for exact results.
- Preserve the existing local deterministic hashed-vector fallback for RAG. Vector results are retrieval candidates, not a complete analytical dataset.

### Citations and Auditability
- Every structured activity record must retain an exact source file, page, and supporting quotation.
- A citation is valid only when it points to an existing indexed/source page **and** supports the associated extracted record. Page existence alone is not sufficient validation.
- For aggregation answers, provide citations for every included activity record and identify excluded/ambiguous records with their reason and citation where available.
- Never cite `manifest.json` as evidence for an APR-content claim. It is valid only for ingestion/coverage metadata.

### Testing and Acceptance Criteria
- Add fixture PDFs or fixture activity records with known expected results for exact aggregation, duplicate handling, planned-versus-completed status, multi-file states, missing pages, OCR-required pages, and zero-result states.
- Add automated tests for routing. At minimum, verify that "Which states have exactly one activity?" reaches structured analytics and never `cross_state_summary` or generic RAG.
- Add automated tests for deterministic SQL/Python results, stable sorting, activity deduplication, citations, and coverage-gate behavior.
- A feature is complete only when it can report: the activity definition, `run_id`, expected/processed/failed file counts, page coverage, unresolved records, qualifying states, and citations for every qualifying record.
