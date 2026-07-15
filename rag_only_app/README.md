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
  - quick APR category prompts.

This RAG-only copy sends all chat questions through hybrid retrieval: FAISS-backed vector search plus BM25-style lexical scoring. It does not use the catalog router or exhaustive cross-state scan router from the original app. When Azure OpenAI/APIM environment variables are configured, the backend sends the retrieved APR evidence to the model so the final answer reads like a public health analyst response instead of raw search snippets. If the LLM is not configured or the call fails, the app falls back to local cited extraction.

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
http://127.0.0.1:8766
```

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

## Retrieval Behavior

This copy intentionally uses one retrieval path for chat:

- Detect requested state names or abbreviations when present.
- Search the indexed APR chunks with hybrid FAISS vector search and BM25-style lexical scoring.
- Send the retrieved evidence to the analyst answer layer.

Inventory questions such as "how many APRs did we receive" are also treated as RAG questions in this copy. The vector backend is shown in the status line. It should read `Vector: faiss` when `faiss-cpu` is installed; otherwise the same vector code falls back to NumPy search.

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

## Optional Gemini/Azure/OpenAI Embeddings

The vector index can use real API embeddings instead of the local hashed vector fallback.

For Gemini embeddings:

```text
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=...
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

For Azure OpenAI/APIM embeddings, use the same Azure tenant/client/APIM settings as the chat layer and add a deployed embedding model or deployment name:

```text
EMBEDDING_PROVIDER=azure
AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

These aliases also work if your environment uses deployment naming:

```text
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=...
AZURE_OPENAI_MODEL_EMBEDDING=...
AZURE_OPENAI_MODEL_EMBEDDINGS=...
```

Direct OpenAI embeddings are optional and only used when `OPENAI_API_KEY` is set:

```text
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

When `EMBEDDING_PROVIDER` is omitted, the app tries Gemini first if `GEMINI_API_KEY` is present, then Azure embeddings, then direct OpenAI embeddings. The app caches document embeddings in `data/embedding_cache.json`. Query embeddings are generated at search time. If no embedding model is configured, or if the embedding call fails, the app falls back to local hashed TF-IDF vectors and still works.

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
- The current vector embeddings are local deterministic hashed text vectors, not external embedding API calls. This keeps the prototype local and auditable while still using FAISS nearest-neighbor search.
