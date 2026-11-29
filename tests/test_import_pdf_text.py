"""Reading a PDF's text for the admin import (ADR-0011)."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest

from tests.pdf_fixtures import build_pdf

pytest.importorskip("pypdf", reason="pypdf is in the optional 'import' dependency group")

_import_pdf = import_module("app.cli.import_pdf")
extract_pdf_text = _import_pdf.extract_pdf_text
ImportRefused = _import_pdf.ImportRefused


def test_text_of_every_page_is_returned_in_order(tmp_path: Path) -> None:
    path = tmp_path / "book.pdf"
    path.write_bytes(build_pdf(["He fixes radios by thinking.", "String beans."]))

    text = extract_pdf_text(path)

    assert text.index("He fixes radios by thinking.") < text.index("String beans.")


def test_a_pdf_without_text_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    path.write_bytes(build_pdf([""]))

    with pytest.raises(ImportRefused, match="no extractable text"):
        extract_pdf_text(path)


def test_a_file_that_is_not_a_pdf_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    path.write_bytes(b"just some text")

    with pytest.raises(ImportRefused, match="not a readable PDF"):
        extract_pdf_text(path)
