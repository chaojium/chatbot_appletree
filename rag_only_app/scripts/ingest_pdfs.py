from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import DATA_DIR, INDEX_PATH, MANIFEST_PATH, PDF_DIR, UPLOAD_PDF_DIR, VISUAL_INDEX_PATH
from app.pdf_ingest import configured_pdf_files, rebuild_index
from app.rag_core import detect_categories, infer_state_from_name

try:
    from pypdf import PdfReader
except ImportError as exc:
    raise SystemExit("pypdf is required. Use the bundled Codex Python runtime.") from exc


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_page(text: str, max_chars: int = 2200) -> list[str]:
    if len(text) <= max_chars:
        return [text] if text else []

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
        else:
            if current:
                chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


def load_visual_documents() -> list[dict]:
    if not VISUAL_INDEX_PATH.exists():
        return []

    payload = json.loads(VISUAL_INDEX_PATH.read_text(encoding="utf-8"))
    documents = []
    for item in payload.get("documents", []):
        text = normalize_text(str(item.get("text", "")))
        if not text:
            continue
        source_file = str(item.get("source_file", ""))
        page = int(item.get("page", 0) or 0)
        evidence_type = str(item.get("evidence_type", "vision")).strip() or "vision"
        state = str(item.get("state") or infer_state_from_name(source_file))
        documents.append(
            {
                "id": item.get("id") or f"{state}-{page}-{evidence_type}",
                "state": state,
                "source_file": source_file,
                "source_path": item.get("source_path", ""),
                "page": page,
                "chunk": int(item.get("chunk", 1) or 1),
                "text": text,
                "categories": detect_categories(text),
                "evidence_type": evidence_type,
            }
        )
    return documents


def main() -> int:
    if not PDF_DIR.exists() and not UPLOAD_PDF_DIR.exists():
        print(f"PDF directory not found: {PDF_DIR}")
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = configured_pdf_files()
    for pdf_path in files:
        print(f"Ingesting {pdf_path.name}")
    payload = rebuild_index(files, INDEX_PATH, MANIFEST_PATH)
    print(
        f"Wrote {INDEX_PATH} with {payload['document_count']} chunks from {len(files)} PDFs "
        f"({payload['visual_document_count']} visual/OCR chunks)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
