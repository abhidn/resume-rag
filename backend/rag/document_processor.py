"""Document processing: extract text from resumes and split into overlapping chunks."""
from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader
from docx import Document as DocxDocument


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def extract_text(file_path: Path) -> str:
    """Extract raw text from a PDF, DOCX, TXT or MD file."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        text = _extract_pdf(file_path)
    elif suffix == ".docx":
        text = _extract_docx(file_path)
    elif suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    return _normalize(text)


def _extract_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _extract_docx(file_path: Path) -> str:
    doc = DocxDocument(str(file_path))
    parts = [p.text for p in doc.paragraphs]
    # Include table cell text (resumes often use tables for layout).
    for table in doc.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def _normalize(text: str) -> str:
    # Collapse excessive whitespace while keeping paragraph breaks.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring sentence/paragraph boundaries."""
    if not text:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    # Split into sentence-ish units first so we don't cut mid-sentence.
    units = re.split(r"(?<=[.!?\n])\s+", text)

    chunks: list[str] = []
    current = ""
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if len(current) + len(unit) + 1 <= chunk_size:
            current = f"{current} {unit}".strip()
        else:
            if current:
                chunks.append(current)
            # Start next chunk with a tail overlap from the previous chunk.
            tail = current[-chunk_overlap:] if chunk_overlap and current else ""
            current = f"{tail} {unit}".strip()
            # A single unit longer than chunk_size is hard-split.
            while len(current) > chunk_size:
                chunks.append(current[:chunk_size])
                current = current[chunk_size - chunk_overlap :]

    if current:
        chunks.append(current)

    return [c for c in (chunk.strip() for chunk in chunks) if c]
