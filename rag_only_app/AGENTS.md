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

## Rules
- Do not mix evidence across states unless the user explicitly asks for a cross-state answer.
- Cite source PDF and page for every substantive answer.
- Return `not found` when retrieved evidence does not support an answer.
- Do not infer or invent counts; only calculate totals where the APR instruction explicitly allows it.
