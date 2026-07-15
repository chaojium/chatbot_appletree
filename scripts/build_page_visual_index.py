from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import DATA_DIR, PDF_DIR, VISUAL_INDEX_PATH
from app.llm_client import describe_page_image, llm_is_configured
from app.rag_core import detect_categories, infer_state_from_name

try:
    from pypdf import PdfReader
except ImportError as exc:
    raise SystemExit("pypdf is required. Use the bundled Codex Python runtime.") from exc


def normalize_text(text: str) -> str:
    return " ".join(str(text or "").split())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build OCR/vision page evidence for APPLETREE APR PDFs."
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Describe rendered PDF pages with the configured OpenAI/Azure model.",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Run local OCR if pytesseract and tesseract are installed.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Optional maximum pages to process across all PDFs. 0 means all pages.",
    )
    parser.add_argument(
        "--state",
        action="append",
        default=[],
        help="Optional state abbreviation to process. Can be repeated.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Rendering DPI for page images.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.vision and not args.ocr:
        print("Nothing to do. Add --ocr, --vision, or both.")
        return 1

    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        print("pdftoppm was not found. Install Poppler or use the bundled Codex runtime.")
        return 1

    ocr_available, ocr_reason = local_ocr_available()
    if args.ocr and not ocr_available:
        print(f"OCR skipped: {ocr_reason}")

    if args.vision and not llm_is_configured():
        print("Vision skipped: no OpenAI/Azure model is configured.")
        args.vision = False

    if args.ocr and not ocr_available:
        args.ocr = False

    if not args.vision and not args.ocr:
        print("No visual extraction method is available.")
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    state_filter = {state.upper() for state in args.state}
    documents = []
    pages_processed = 0

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    with tempfile.TemporaryDirectory(prefix="apr_page_images_") as temp_root:
        temp_dir = Path(temp_root)
        for pdf_path in pdfs:
            state = infer_state_from_name(pdf_path.name)
            if state_filter and state not in state_filter:
                continue

            reader = PdfReader(str(pdf_path))
            page_count = len(reader.pages)
            for page_number in range(1, page_count + 1):
                if args.max_pages and pages_processed >= args.max_pages:
                    break

                image_path = render_page(pdftoppm, pdf_path, page_number, temp_dir, args.dpi)
                page_docs = []
                if args.ocr:
                    ocr_text = run_local_ocr(image_path)
                    if ocr_text:
                        page_docs.append(
                            make_document(pdf_path, state, page_number, "ocr", ocr_text, len(page_docs) + 1)
                        )

                if args.vision:
                    prompt = (
                        "Describe only information visible on this APPLETREE APR PDF page image. "
                        "Focus on figures, charts, maps, diagrams, image-only tables, labels, captions, "
                        "and values that may not be extractable as normal PDF text. Do not infer missing values. "
                        "If no meaningful visual-only information is visible, say 'not found'."
                    )
                    vision_text = describe_page_image(image_path.read_bytes(), prompt)
                    if vision_text and vision_text.lower().strip() != "not found":
                        page_docs.append(
                            make_document(
                                pdf_path,
                                state,
                                page_number,
                                "vision",
                                vision_text,
                                len(page_docs) + 1,
                            )
                        )

                documents.extend(page_docs)
                pages_processed += 1
                print(f"{pdf_path.name} page {page_number}: added {len(page_docs)} visual/OCR chunks")

            if args.max_pages and pages_processed >= args.max_pages:
                break

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pdf_dir": str(PDF_DIR),
        "documents": documents,
        "page_count_processed": pages_processed,
        "document_count": len(documents),
        "methods": {
            "ocr": bool(args.ocr),
            "vision": bool(args.vision),
            "ocr_note": ocr_reason,
        },
    }
    VISUAL_INDEX_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {VISUAL_INDEX_PATH} with {len(documents)} visual/OCR chunks.")
    print("Run scripts\\ingest_pdfs.py again to merge these chunks into the main RAG index.")
    return 0


def local_ocr_available() -> tuple[bool, str]:
    if not shutil.which("tesseract"):
        return False, "tesseract executable was not found."
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        return False, f"local OCR package missing: {exc.name}."
    return True, "local OCR available."


def render_page(pdftoppm: str, pdf_path: Path, page_number: int, temp_dir: Path, dpi: int) -> Path:
    prefix = temp_dir / f"{pdf_path.stem}_page_{page_number}"
    command = [
        pdftoppm,
        "-f",
        str(page_number),
        "-l",
        str(page_number),
        "-r",
        str(dpi),
        "-png",
        str(pdf_path),
        str(prefix),
    ]
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    matches = sorted(temp_dir.glob(f"{prefix.name}*.png"))
    if not matches:
        raise RuntimeError(f"pdftoppm did not create an image for {pdf_path.name} page {page_number}")
    return matches[0]


def run_local_ocr(image_path: Path) -> str:
    import pytesseract
    from PIL import Image

    with Image.open(image_path) as image:
        return normalize_text(pytesseract.image_to_string(image))


def make_document(
    pdf_path: Path,
    state: str,
    page_number: int,
    evidence_type: str,
    text: str,
    chunk: int,
) -> dict:
    clean_text = normalize_text(text)
    return {
        "id": f"{state}-{page_number}-{evidence_type}-{chunk}",
        "state": state,
        "source_file": pdf_path.name,
        "source_path": str(pdf_path),
        "page": page_number,
        "chunk": chunk,
        "text": clean_text,
        "categories": detect_categories(clean_text),
        "evidence_type": evidence_type,
    }


if __name__ == "__main__":
    raise SystemExit(main())
