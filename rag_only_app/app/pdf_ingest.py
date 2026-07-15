from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from app.config import INDEX_PATH, MANIFEST_PATH, PDF_DIR, UPLOAD_PDF_DIR, VISUAL_INDEX_PATH
from app.rag_core import detect_categories, infer_state_from_name

try:
    from pypdf import PdfReader
except ImportError as exc:  # pragma: no cover - startup dependency check
    raise RuntimeError("pypdf is required. Use the bundled Codex Python runtime.") from exc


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


def extract_pdf_documents(pdf_path: Path) -> list[dict]:
    state = infer_state_from_name(pdf_path.name)
    documents = []
    reader = PdfReader(str(pdf_path))
    for page_index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        page_text = normalize_text(raw_text)
        for chunk_index, chunk in enumerate(chunk_page(page_text), start=1):
            documents.append(
                {
                    "id": f"{state}-{page_index}-{chunk_index}",
                    "state": state,
                    "source_file": pdf_path.name,
                    "source_path": str(pdf_path),
                    "page": page_index,
                    "chunk": chunk_index,
                    "text": chunk,
                    "categories": detect_categories(chunk),
                    "evidence_type": "pdf_text",
                }
            )
    return documents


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


def configured_pdf_files() -> list[Path]:
    files = []
    if PDF_DIR.exists():
        files.extend(PDF_DIR.glob("*.pdf"))
    if UPLOAD_PDF_DIR.exists():
        files.extend(UPLOAD_PDF_DIR.glob("*.pdf"))
    return sorted(files, key=lambda path: path.name.lower())


def rebuild_index(
    pdf_files: list[Path] | None = None,
    index_path: Path = INDEX_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> dict:
    pdf_files = pdf_files if pdf_files is not None else configured_pdf_files()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    documents = []
    for pdf_path in pdf_files:
        documents.extend(extract_pdf_documents(pdf_path))

    visual_documents = load_visual_documents()
    documents.extend(visual_documents)
    return write_index_payload(documents, pdf_files, visual_documents, index_path, manifest_path)


def append_pdf_to_index(
    pdf_path: Path,
    index_path: Path = INDEX_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> dict:
    if not index_path.exists():
        return rebuild_index(index_path=index_path, manifest_path=manifest_path)

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    existing_documents = [
        doc
        for doc in payload.get("documents", [])
        if doc.get("source_file") != pdf_path.name
    ]
    new_documents = extract_pdf_documents(pdf_path)
    documents = existing_documents + new_documents

    source_paths: dict[str, Path] = {}
    for doc in documents:
        source_file = str(doc.get("source_file", ""))
        source_path = str(doc.get("source_path", ""))
        if source_file and source_path:
            source_paths[source_file] = Path(source_path)
    pdf_files = sorted(source_paths.values(), key=lambda path: path.name.lower())
    visual_documents = [
        doc
        for doc in documents
        if str(doc.get("evidence_type", "pdf_text")) in {"ocr", "vision"}
    ]
    return write_index_payload(documents, pdf_files, visual_documents, index_path, manifest_path)


def write_index_payload(
    documents: list[dict],
    pdf_files: list[Path],
    visual_documents: list[dict],
    index_path: Path,
    manifest_path: Path,
) -> dict:
    evidence_type_counts: dict[str, int] = {}
    for doc in documents:
        evidence_type = str(doc.get("evidence_type", "pdf_text"))
        evidence_type_counts[evidence_type] = evidence_type_counts.get(evidence_type, 0) + 1

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pdf_dir": str(PDF_DIR),
        "upload_pdf_dir": str(UPLOAD_PDF_DIR),
        "file_count": len({path.name for path in pdf_files}),
        "document_count": len(documents),
        "pdf_text_document_count": len(documents) - len(visual_documents),
        "visual_document_count": len(visual_documents),
        "visual_index_path": str(VISUAL_INDEX_PATH),
        "evidence_type_counts": evidence_type_counts,
        "states": sorted({doc["state"] for doc in documents}),
        "documents": documents,
    }
    index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {key: value for key, value in payload.items() if key != "documents"}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return payload
