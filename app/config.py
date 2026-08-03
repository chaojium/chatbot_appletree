from pathlib import Path
import os


DEFAULT_PDF_DIR = (
    r"C:\Users\ugc8\OneDrive - CDC\AI_SME\AI (OCDAP)"
    r"\OneDrive_2026-07-07\Edits for AI Review"
)

PDF_DIR = Path(os.environ.get("APR_PDF_DIR", DEFAULT_PDF_DIR))
DATA_DIR = Path(os.environ.get("APR_DATA_DIR", "data"))
INDEX_PATH = DATA_DIR / "apr_index.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"
ACTIVITY_DB_PATH = DATA_DIR / "activity_records.sqlite3"
ACTIVITY_EXTRACTION_MANIFEST_PATH = DATA_DIR / "activity_extraction_manifest.json"
VISUAL_INDEX_PATH = DATA_DIR / "page_visuals.json"
PAGE_IMAGE_DIR = DATA_DIR / "page_images"
UPLOAD_PDF_DIR = Path(os.environ.get("APR_UPLOAD_PDF_DIR", DATA_DIR / "uploaded_pdfs"))
