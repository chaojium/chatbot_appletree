from __future__ import annotations

import cgi
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import json
import os
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import ACTIVITY_DB_PATH, INDEX_PATH, MANIFEST_PATH, PDF_DIR, UPLOAD_PDF_DIR
from app.activity_store import get_latest_run
from app.llm_client import get_config_status
from app.pdf_ingest import append_pdf_to_index
from app.rag_core import AprIndex, CHAT_RETRIEVAL_LIMIT, build_answer
from app.report_export import REPORT_CONTENT_TYPE, build_report_docx, report_filename


STATIC_DIR = ROOT / "static"
DEFAULT_HOST = "0.0.0.0" if os.environ.get("WEBSITE_SITE_NAME") else "127.0.0.1"
HOST = os.environ.get("HOST", DEFAULT_HOST)
PORT = int(os.environ.get("PORT") or os.environ.get("SERVER_PORT") or "8765")


class ApiHandler(SimpleHTTPRequestHandler):
    index: AprIndex

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        print(f"{self.address_string()} - {format % args}")

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            return self.send_json(self.status_payload())
        if parsed.path == "/api/search":
            params = parse_qs(parsed.query)
            query = params.get("q", [""])[0]
            states = params.get("state", [])
            limit = int(params.get("limit", [str(CHAT_RETRIEVAL_LIMIT)])[0])
            results = self.index.search(query, states or None, limit=limit)
            return self.send_json({"results": [result.to_dict() for result in results]})
        if parsed.path.startswith("/api/pdf/"):
            filename = unquote(parsed.path.removeprefix("/api/pdf/"))
            return self.send_pdf(filename)
        if parsed.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/upload":
            return self.handle_upload()
        if parsed.path == "/api/export-report":
            return self.handle_export_report()
        if parsed.path != "/api/chat":
            self.send_error(404, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        try:
            payload = json.loads(body or "{}")
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        question = str(payload.get("question", "")).strip()
        states = payload.get("states") or None
        if not question:
            self.send_error(400, "Question is required")
            return

        response = build_answer(question, self.index, states)
        return self.send_json(response)

    def handle_export_report(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        try:
            payload = json.loads(body or "{}")
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        answer = str(payload.get("answer", "")).strip()
        question = str(payload.get("question", "")).strip()
        citations = payload.get("citations") or []
        if not answer:
            self.send_error(400, "Answer content is required")
            return
        if not isinstance(citations, list):
            citations = []

        try:
            data = build_report_docx(answer, citations, question)
        except Exception as exc:
            self.send_error(500, f"Could not build Word report: {exc}")
            return

        filename = report_filename(answer)
        self.send_response(200)
        self.send_header("Content-Type", REPORT_CONTENT_TYPE)
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_upload(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self.send_error(400, "Upload must use multipart/form-data")
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": content_type,
                "CONTENT_LENGTH": self.headers.get("Content-Length", "0"),
            },
        )
        fields = form["pdfs"] if "pdfs" in form else form["file"] if "file" in form else []
        if not isinstance(fields, list):
            fields = [fields]

        UPLOAD_PDF_DIR.mkdir(parents=True, exist_ok=True)
        uploaded = []
        skipped = []
        for field in fields:
            filename = sanitize_pdf_filename(getattr(field, "filename", "") or "")
            if not filename:
                skipped.append({"filename": getattr(field, "filename", ""), "reason": "not a PDF"})
                continue
            target = unique_upload_path(UPLOAD_PDF_DIR / filename)
            data = field.file.read()
            if not data:
                skipped.append({"filename": filename, "reason": "empty file"})
                continue
            target.write_bytes(data)
            uploaded.append({"filename": target.name, "bytes": len(data)})

        if uploaded:
            try:
                payload = {}
                for item in uploaded:
                    payload = append_pdf_to_index(UPLOAD_PDF_DIR / item["filename"], INDEX_PATH, MANIFEST_PATH)
                type(self).index = AprIndex(INDEX_PATH)
            except Exception as exc:
                for item in uploaded:
                    (UPLOAD_PDF_DIR / item["filename"]).unlink(missing_ok=True)
                self.send_error(500, f"Upload saved, but indexing failed: {exc}")
                return
        else:
            payload = {}

        return self.send_json(
            {
                "uploaded": uploaded,
                "skipped": skipped,
                "manifest": {key: value for key, value in payload.items() if key != "documents"},
                "states": type(self).index.states,
                "vector_backend": type(self).index.vector_backend,
                "vector_embedding_provider": type(self).index.vector_embedding_provider,
                "vector_embedding_model": type(self).index.vector_embedding_model,
            }
        )

    def status_payload(self) -> dict:
        manifest = {}
        if MANIFEST_PATH.exists():
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        activity_run = get_latest_run() if ACTIVITY_DB_PATH.exists() else None
        return {
            "indexed": INDEX_PATH.exists(),
            "index_path": str(INDEX_PATH),
            "manifest": manifest,
            "states": self.index.states,
            "vector_backend": self.index.vector_backend,
            "vector_embedding_provider": self.index.vector_embedding_provider,
            "vector_embedding_model": self.index.vector_embedding_model,
            "available_years": self.index.available_years,
            "structured_analytics": activity_run,
            "llm": get_config_status(),
        }

    def send_json(self, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_pdf(self, filename: str) -> None:
        if not filename or "/" in filename or "\\" in filename:
            self.send_error(400, "Invalid PDF filename")
            return

        pdf_path = resolve_pdf_path(filename)
        if not pdf_path:
            self.send_error(404, "PDF not found")
            return

        data = pdf_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Disposition", f'inline; filename="{pdf_path.name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def sanitize_pdf_filename(filename: str) -> str:
    name = Path(filename).name
    if not name.lower().endswith(".pdf"):
        return ""
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name).stem).strip(" ._")
    if not stem:
        return ""
    return f"{stem}.pdf"


def unique_upload_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for index in range(2, 1000):
        candidate = path.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not create a unique upload name for {path.name}")


def resolve_pdf_path(filename: str) -> Path | None:
    if not filename or "/" in filename or "\\" in filename:
        return None

    for root in [PDF_DIR, UPLOAD_PDF_DIR]:
        if not root.exists():
            continue
        pdf_root = root.resolve()
        pdf_path = (pdf_root / filename).resolve()
        if pdf_root in pdf_path.parents and pdf_path.suffix.lower() == ".pdf" and pdf_path.exists():
            return pdf_path
    return None


def main() -> int:
    ApiHandler.index = AprIndex(INDEX_PATH)
    server = ThreadingHTTPServer((HOST, PORT), ApiHandler)
    print(f"APR RAG Analyst running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
