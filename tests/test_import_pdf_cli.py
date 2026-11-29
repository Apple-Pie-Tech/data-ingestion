"""The import-pdf command line: refusals that need no AWS at all (ADR-0011)."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest

from tests.pdf_fixtures import build_pdf

_import_pdf = import_module("app.cli.import_pdf")

USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"


@pytest.fixture(autouse=True)
def no_aws(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("AWS was reached before the refusal")

    monkeypatch.setattr(_import_pdf, "open_import_session", refuse)


@pytest.fixture
def book(tmp_path: Path) -> Path:
    path = tmp_path / "book.pdf"
    path.write_bytes(build_pdf(["A page."]))
    return path


def test_a_non_uuid_user_exits_with_an_error(
    book: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _import_pdf.main(["--user", "not-a-uuid", str(book)]) == 2
    assert "UUID" in capsys.readouterr().err


def test_without_a_supabase_admin_key_the_import_is_refused(
    book: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)

    assert _import_pdf.main(["--user", USER_ID, str(book)]) == 2
    assert "SUPABASE_SECRET_KEY" in capsys.readouterr().err


def test_a_missing_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_test")

    assert _import_pdf.main(["--user", USER_ID, str(tmp_path / "missing.pdf")]) == 2
    assert "missing.pdf" in capsys.readouterr().err


def test_root_credentials_are_refused_because_root_cannot_assume_the_role() -> None:
    class Sts:
        def get_caller_identity(self) -> dict[str, str]:
            return {"Account": "123456789012", "Arn": "arn:aws:iam::123456789012:root"}

    with pytest.raises(_import_pdf.ImportRefused, match="root"):
        _import_pdf.resolve_operator(
            Sts(), "arn:aws:iam::123456789012:role/applepie-dev-pdf-import"
        )


def test_an_operator_already_in_the_import_role_keeps_its_session() -> None:
    class Sts:
        def get_caller_identity(self) -> dict[str, str]:
            return {
                "Account": "123456789012",
                "Arn": "arn:aws:sts::123456789012:assumed-role/applepie-dev-pdf-import/filipp",
            }

    operator, needs_assume = _import_pdf.resolve_operator(
        Sts(), "arn:aws:iam::123456789012:role/applepie-dev-pdf-import"
    )

    assert operator == "arn:aws:sts::123456789012:assumed-role/applepie-dev-pdf-import/filipp"
    assert needs_assume is False
