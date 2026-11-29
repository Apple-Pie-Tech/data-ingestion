"""Admin-only PDF import into an existing user's private data (ADR-0011).

Not part of the deployed service: ``pypdf`` lives in the optional ``import``
dependency group, which the Lambda image never installs, and is imported only
when a PDF is read.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path


class ImportRefused(RuntimeError):
    """The import was refused before anything was written."""


def extract_pdf_text(path: Path) -> str:
    """Every page's text, in page order, separated by blank lines."""
    pypdf = import_module("pypdf")
    try:
        reader = pypdf.PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
    except pypdf.errors.PyPdfError as exc:
        raise ImportRefused(f"{path} is not a readable PDF: {exc}") from exc

    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        # A scanned book has images, not text; there is no OCR here.
        raise ImportRefused(f"{path} has no extractable text (a scan needs OCR first)")
    return text
