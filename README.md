# APR RAG Analyst

Local prototype for searching and chatting over 30 APPLETREE APR PDF files.

## What It Does

- Extracts each PDF page into a local JSON index.
- Optionally merges page-level OCR or vision descriptions for figures, scans, charts, and image-only content.
- Tracks `state`, `source_file`, `page`, and text for every chunk.
- Provides a browser UI for:
  - state-filtered search,
  - chat-style questions,
  - cited source snippets,
- quick APR category prompts,
- topic highlighting in answers and evidence snippets for supported terms and synonyms (for example, vapor intrusion, soil vapor, soil gas, and indoor air).

The retrieval engine uses a local hybrid search path: deterministic metadata routing for inventory questions, exhaustive keyword/profile scans augmented with per-state FAISS vector candidates for "which states have X" questions, and FAISS-backed vector search plus BM25-style lexical scoring for normal RAG questions. When Azure OpenAI/APIM environment variables are configured, the backend sends the retrieved APR evidence to the model so the final answer reads like a public health analyst response instead of raw search snippets. If the LLM is not configured or the call fails, the app falls back to local cited extraction.

The deterministic router remains authoritative for exact analytics, clear inventory questions, known state scope, and other protected routes. When catalog, report-content, and cross-state signals overlap, a constrained LLM classifier may adjudicate among known routes. Low-confidence or malformed classifier results use evidence-grounded general RAG only when the question does not require an exact, exhaustive, absence, or unresolved-scope answer.

## Setup

The PDF folder defaults to:

```text
C:\Users\ugc8\OneDrive - CDC\AI_SME\AI (OCDAP)\OneDrive_2026-07-07\Edits for AI Review
```

If the files move, set `APR_PDF_DIR` before ingesting.

## Commands

Using the bundled Codex Python runtime:

```powershell
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m pip install faiss-cpu
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\ingest_pdfs.py
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' app\server.py
```

Then open:

```text
http://127.0.0.1:8765
```

## Azure App Service Deployment

This app can run on Azure App Service using the built-in Linux Python runtime.
Use Python 3.12 unless the upload handler is updated to remove the standard
library `cgi` module dependency.

Recommended App Service settings:

```text
Startup Command: startup.txt
```

Add the values from `.env.example` as App Service application settings instead
of deploying a `.env` file. For persistent uploads, indexes, caches, and the
SQLite activity store, set `APR_DATA_DIR` and `APR_UPLOAD_PDF_DIR` to a durable
mounted storage location rather than relying on files bundled with the app
deployment.

## Uploading PDFs Into Knowledge

Use the **Choose PDFs** and **Upload** controls in the top bar to add one or more PDFs to the local knowledge base. Uploaded PDFs are saved under:

```text
data\uploaded_pdfs
```

After upload, the backend extracts PDF text, appends the new chunks to `data/apr_index.json`, rewrites `data/manifest.json`, and reloads the in-memory FAISS vector index. Uploaded PDF source links are available through the same Evidence panel and `/api/pdf/<filename>` route.

To rebuild the full knowledge base from the original PDF folder plus any uploaded PDFs:

```powershell
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\ingest_pdfs.py
```

Uploaded PDFs are local data and are ignored by git.

## Retrieval Routing

The app routes questions before retrieval:

- `clarification_required`: bounded references such as “all four states,”
  “both states,” or “these states” pause before retrieval unless the matching
  state set is named or selected. This is distinct from the global phrase “all
  states.” The browser retains a pending clarification, so a concise affirmative
  reply such as “Yes” reuses the original question and applies the suggested
  state set instead of treating “Yes” as a new search query. Suggested states
  are temporary for that confirmed request and do not become persistent filters
  for later questions; manually selected filters remain persistent.
- `catalog`: inventory questions such as "how many APRs did we receive for 2025" are answered from manifest metadata, with year filtering.
- `cross_state_scan`: broad content questions such as "which states have vapor intrusion activity" scan all indexed chunks and add the top vector candidates from each state before evidence validation.
- `cross_state_metric`: ranked content questions such as "which state reported the highest number of completed health consultations" scan all states, separate distinct reported measures, and rank only the measure requested. Related numbered evidence that is planned, in progress, historical, or a different subtype is disclosed but not counted.
- `rag_llm`: state-specific or content-summary questions use hybrid vector/BM25 retrieval and then the analyst LLM answer layer.

The vector backend is shown in the status line. It should read `Vector: faiss` when `faiss-cpu` is installed; otherwise the same vector code falls back to NumPy search.

### Metric interpretation

The app does not combine similar-looking metrics. For example, a Health Consultation and a Letter Health Consultation remain separate reported measures. When a user asks for completed Health Consultations, the response ranks only explicitly completed HCs and shows related LHC, draft, planned, progress-only, or historical counts separately with the reason they were excluded.

All answer paths apply evidence-role filtering: directly qualifying evidence is
shown in the main findings, excluded evidence is reduced to a short status
reason, and full raw passages remain in the clickable Evidence panel.

## Structured analytics and human review

`data/apr_index.json` remains the passage-level RAG index. Exact corpus-wide counts, rankings, comparisons, equality/absence claims, and deterministic analytical listings use the separate SQLite analytics store at `data/activity_records.sqlite3`. A positive request such as “list all states with vapor intrusion activity” remains evidence discovery from indexed passages, not an exact activity count.

Every normal PDF ingest creates a new immutable coverage run that records source checksums, page extraction status, and unresolved pages. Until coverage is complete and structured records are accepted, questions that depend on exact activity identity, deduplication, or complete-corpus absence return a transparent unsupported/partial-coverage response.

Identifiable APR metric questions use a two-tier workflow. If authoritative
reviewed records are unavailable, the app immediately returns the bounded,
LLM-validated evidence result and labels it provisional and pending human
review. Human review can then accept, correct, or reject ambiguous measures.
Questions that require exact activity identity, deduplication, or a
complete-corpus absence claim remain blocked until reviewed records and coverage
support them.

Annual and multi-column metric tables receive an additional cell-level evidence
audit. Each value must be explicitly associated with the requested measure in
the same source sentence, clause, or table row. A neighboring measure on the
same page is not treated as a synonym, even if the two values happen to match in
one reporting year.

For named-state questions that combine a metric with a causal explanation (for
example, asking which year peaked and what drove the peak), the app uses the
document-analysis path so the numeric evidence and explanatory APR context stay
together. Metric-only counts and comparisons remain on structured analytics.

Independent cross-state LLM validation and synthesis batches run concurrently
to reduce interactive wait time. `CROSS_STATE_LLM_WORKERS` controls the bounded
concurrency (default `3`, maximum `4`); set it to `1` if an API gateway requires
strictly sequential requests.

To stage LLM-extracted activity and metric candidates for review, run a deliberately bounded batch first:

```powershell
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\extract_activity_candidates.py --state RI --max-batches 2
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\review_activity_records.py
```

Candidates with low confidence or possible duplicates are added to the review queue and are excluded from exact aggregation until accepted. Use `--accept REVIEW_ID` or `--reject REVIEW_ID` with the review script to record a decision.

### Topic highlighting

After a chat response returns, the browser highlights the searched topic and supported synonyms in the answer and its evidence snippets. Highlighting is applied by the browser to text nodes only; it does not modify source evidence, citations, PDF links, or exported reports.

## Optional Azure OpenAI/APIM Answer Layer

Set these values in `.env` or in your local environment before running `run_app.cmd`. Do not commit real secrets to this repo.

```powershell
$env:AZURE_TENANT_ID="..."
$env:AZURE_CLIENT_ID="..."
$env:AZURE_CLIENT_SECRET="..."
$env:APIM_SUBSCRIPTION_KEY="..."
$env:AZURE_OPENAI_SCOPE="..."
$env:AZURE_OPENAI_ENDPOINT="https://..."
$env:AZURE_OPENAI_MODEL="gpt5.5-dgw-default"
$env:AZURE_OPENAI_API_VERSION="2024-10-21"
```

Or create a local `.env` file:

```text
AZURE_TENANT_ID=...
AZURE_CLIENT_ID=...
AZURE_CLIENT_SECRET=...
APIM_SUBSCRIPTION_KEY=...
AZURE_OPENAI_SCOPE=...
AZURE_OPENAI_ENDPOINT=https://...
AZURE_OPENAI_MODEL=gpt5.5-dgw-default
AZURE_OPENAI_API_VERSION=2024-10-21
```

When the Azure variables are configured, the backend gets an Azure AD access token, calls the APIM Azure OpenAI chat completions route after retrieving relevant APR evidence, and returns the model-written analyst answer. When the Azure call is not configured or fails, the app still runs in local fallback mode.

## Optional Azure OpenAI/APIM Embeddings

The vector index can use your deployed Azure OpenAI embedding models instead of the local hashed-vector fallback. Use `text-embedding-3-small-dgw-default` by default for a good quality/cost balance:

```text
EMBEDDING_PROVIDER=azure
AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-3-small-dgw-default
```

Other available deployments:

```text
AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-3-large-dgw-default
AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-ada-002-dgw-default
```

These aliases also work if your environment uses deployment naming:

```text
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=...
AZURE_OPENAI_MODEL_EMBEDDING=...
AZURE_OPENAI_MODEL_EMBEDDINGS=...
```

The app caches document embeddings in `data/embedding_cache.json`. Query embeddings are generated at search time. If no embedding model is configured, or if the embedding call fails, the app falls back to local hashed TF-IDF vectors and still works.

## Optional Figure / OCR Index

The default RAG index uses embedded PDF text. To add figure-aware evidence, build a visual index first, then rerun the normal ingest:

```powershell
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\build_page_visual_index.py --vision
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\ingest_pdfs.py
```

For a small test run:

```powershell
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\build_page_visual_index.py --vision --state AR --max-pages 3
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\ingest_pdfs.py
```

Local OCR is also supported when Tesseract and `pytesseract` are installed:

```powershell
& 'C:\Users\ugc8\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts\build_page_visual_index.py --ocr --vision
```

The script writes `data/page_visuals.json`. The next normal ingest merges those chunks into `data/apr_index.json` with `evidence_type` values of `pdf_text`, `ocr`, or `vision`, and the Evidence panel labels them.

## Current Limitations

- OCR requires local Tesseract. Without it, use `--vision` for page-image descriptions.
- Vision indexing calls the configured OpenAI/Azure model for rendered page images, so full-document runs can take time and use API quota.
- External Azure OpenAI/APIM embeddings are optional. Without a configured embedding deployment, the app uses local deterministic hashed text vectors and still supports FAISS nearest-neighbor search.
