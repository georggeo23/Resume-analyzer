"""
parser.py
---------
Extracts raw text from uploaded resume / job description files.
Supports PDF (via PyMuPDF) and DOCX (via python-docx). Plain .txt is
also supported for convenience when pasting a job description as a file.
"""

from __future__ import annotations

import io

import docx
import fitz  # PyMuPDF


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF given as raw bytes."""
    text_parts = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX given as raw bytes."""
    document = docx.Document(io.BytesIO(file_bytes))
    parts = [para.text for para in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")


def extract_text(filename: str, file_bytes: bytes) -> str:
    """
    Dispatch to the right extractor based on file extension.
    `filename` is only used to determine the file type.
    """
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    if lower.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    if lower.endswith(".txt"):
        return extract_text_from_txt(file_bytes)
    raise ValueError(f"Unsupported file type for '{filename}'. Use PDF, DOCX, or TXT.")