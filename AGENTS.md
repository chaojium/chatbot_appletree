# APR RAG Analyst App

## Goal
Build a local retrieval-augmented search and chat prototype for APPLETREE Annual Performance Report PDFs. The app should answer only from extracted APR evidence and preserve state, source file, and page references.

## Stack
- Python standard-library HTTP server
- `pypdf` for PDF text extraction
- Plain HTML/CSS/JavaScript frontend
- Local JSON index under `data/`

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
- `build_cross_state_summary_answer()`: Handles broad state-by-state topic questions. It scans indexed chunks, validates candidates with the LLM, summarizes in batches, and groups no-evidence reasons.
- `build_topic_document_listing_answer()`: Handles report/file topic listing questions and returns readable reasons for why each report matched.
- `build_answer()`: Top-level answer builder called by `server.py`; this is where route selection branches into catalog, cross-state, report listing, or normal RAG.

### Frontend
- `static/index.html`: Browser UI shell.
- `static/app.js`: Client-side app behavior, including search/chat calls, upload handling, evidence display, and report export actions.
- `static/styles.css`: UI styling.

### Data Files
- `data/apr_index.json`: Runtime chunk index used by the app. Stores extracted PDF text chunks and metadata such as state, source file, page, chunk id, and evidence type. This is not the same as the old `rag_only_app/data` index.
- `data/manifest.json`: Inventory metadata derived from the indexed PDFs, including file count, state/year coverage, page counts, file sizes, chunk counts, and extraction quality indicators.
- `data/embedding_cache.json`: Cached document embeddings for vector search. Delete/rebuild only when intentionally refreshing embeddings.
- `data/uploaded_pdfs/`: PDFs uploaded through the UI.

### Scripts and Run Helpers
- `scripts/ingest_pdfs.py`: Rebuilds or refreshes the APR index from configured source PDFs and uploaded PDFs.
- `scripts/build_page_visual_index.py`: Optional OCR/vision indexing for scanned or image-heavy PDF pages. Writes visual evidence that normal ingest can merge into `apr_index.json`.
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
