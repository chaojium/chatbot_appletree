from __future__ import annotations

from io import BytesIO
import re
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


REPORT_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def build_report_docx(answer: str, citations: list[dict[str, Any]], question: str = "") -> bytes:
    document = Document()
    configure_document(document)
    answer = answer.strip() or "No response content was provided."
    if is_structured_report(answer):
        add_report_body(document, answer)
    else:
        add_general_response_body(document, answer, question)
    if citations:
        add_evidence_appendix(document, citations)
    add_footer(document)

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def is_structured_report(answer: str) -> bool:
    return (
        "APPLETREE Annual Performance Report Findings" in answer
        and "## Summary of Activities by Category" in answer
        and "## Table: Extracted Values Only" in answer
    )


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.05

    for style_name, size, color in [
        ("Heading 1", 16, RGBColor(31, 78, 121)),
        ("Heading 2", 13, RGBColor(31, 78, 121)),
        ("Heading 3", 11, RGBColor(47, 84, 150)),
    ]:
        style = styles[style_name]
        style.font.name = "Aptos"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(8)
        style.paragraph_format.space_after = Pt(4)


def add_report_body(document: Document, answer: str) -> None:
    lines = answer.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if is_markdown_table_start(lines, index):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            add_markdown_table(document, table_lines)
            continue
        if stripped == "---":
            document.add_paragraph()
            index += 1
            continue
        if stripped.startswith("# "):
            paragraph = document.add_paragraph(style="Heading 1")
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.add_run(clean_inline_markdown(stripped[2:])).bold = True
        elif stripped.startswith("## "):
            document.add_paragraph(clean_inline_markdown(stripped[3:]), style="Heading 2")
        elif stripped.startswith("### "):
            document.add_paragraph(clean_inline_markdown(stripped[4:]), style="Heading 3")
        elif stripped.startswith("- "):
            add_bullet(document, stripped[2:])
        elif re.match(r"^\d+\.\s+", stripped):
            add_numbered_item(document, re.sub(r"^\d+\.\s+", "", stripped))
        else:
            add_rich_paragraph(document, stripped)
        index += 1


def add_general_response_body(document: Document, answer: str, question: str = "") -> None:
    document.add_paragraph("APR Analyst Response", style="Heading 1")
    if question.strip():
        document.add_paragraph("Question", style="Heading 2")
        add_rich_paragraph(document, question.strip())
    document.add_paragraph("Answer", style="Heading 2")
    add_report_body(document, answer)


def add_rich_paragraph(document: Document, text: str, style: str | None = None):
    paragraph = document.add_paragraph(style=style)
    append_rich_text(paragraph, text)
    return paragraph


def add_bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    append_rich_text(paragraph, text)


def add_numbered_item(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Number")
    append_rich_text(paragraph, text)


def append_rich_text(paragraph, text: str) -> None:
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(clean_inline_markdown(part[2:-2]))
            run.bold = True
        else:
            paragraph.add_run(clean_inline_markdown(part))


def clean_inline_markdown(text: str) -> str:
    return text.replace("**", "").replace("__", "").strip()


def is_markdown_table_start(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    return lines[index].strip().startswith("|") and bool(re.match(r"^\s*\|?\s*:?-{3,}", lines[index + 1]))


def split_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def add_markdown_table(document: Document, table_lines: list[str]) -> None:
    if len(table_lines) < 2:
        return
    headers = split_markdown_row(table_lines[0])
    rows = [split_markdown_row(line) for line in table_lines[2:]]
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True

    header_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        cell = header_cells[idx]
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(clean_inline_markdown(header))
        run.bold = True

    for row_values in rows:
        cells = table.add_row().cells
        for idx, cell in enumerate(cells):
            value = row_values[idx] if idx < len(row_values) else ""
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            append_rich_text(paragraph, value)

    document.add_paragraph()


def add_evidence_appendix(document: Document, citations: list[dict[str, Any]]) -> None:
    document.add_section(WD_SECTION.NEW_PAGE)
    document.add_paragraph("Evidence Appendix", style="Heading 1")
    note = document.add_paragraph()
    note.add_run("Sources are the PDF evidence records returned with the chat response.").italic = True

    table = document.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["#", "State", "Source PDF", "Page", "Snippet"]
    for idx, header in enumerate(headers):
        paragraph = table.rows[0].cells[idx].paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(header)
        run.bold = True

    for idx, citation in enumerate(citations, start=1):
        cells = table.add_row().cells
        values = [
            str(idx),
            str(citation.get("state", "")),
            str(citation.get("source_file", "")),
            str(citation.get("page", "")),
            compact_snippet(str(citation.get("snippet", ""))),
        ]
        for cell, value in zip(cells, values):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.paragraphs[0].add_run(value)


def compact_snippet(text: str, limit: int = 500) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def add_footer(document: Document) -> None:
    section = document.sections[0]
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Generated by APR Analyst")
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(89, 89, 89)


def report_filename(answer: str, fallback: str = "appletree_apr_report.docx") -> str:
    first_line = next((line.strip("# ").strip() for line in answer.splitlines() if line.strip()), "")
    if not is_structured_report(answer):
        first_line = "APR Analyst Response"
    if not first_line:
        return fallback
    name = re.sub(r"[^A-Za-z0-9._ -]+", "_", first_line).strip(" ._")
    name = re.sub(r"\s+", "_", name)
    if not name:
        return fallback
    return f"{name[:120]}.docx"
