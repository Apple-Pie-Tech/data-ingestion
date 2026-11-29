"""The admin PDF import end to end, on doubles at its ports (ADR-0011)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from tests.pdf_fixtures import build_pdf

pytest.importorskip("pypdf", reason="pypdf is in the optional 'import' dependency group")

_import_pdf = import_module("app.cli.import_pdf")
_schemas = import_module("app.schemas")
import_pdf = _import_pdf.import_pdf
ImportRefused = _import_pdf.ImportRefused
IngestResult = _schemas.IngestResult

USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
OPERATOR = "arn:aws:iam::123456789012:user/operator"
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


@dataclass
class FakeDirectory:
    known: set[str] = field(default_factory=lambda: {USER_ID})
    asked: list[str] = field(default_factory=list)

    def exists(self, user_id: str) -> bool:
        self.asked.append(user_id)
        return user_id in self.known


@dataclass
class FakeService:
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def ingest(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return IngestResult(input_id=kwargs["metadata"].input_id, status="indexed", chunks=7)


@dataclass
class FakeQueue:
    sent: list[tuple[str, str]] = field(default_factory=list)

    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None:
        self.sent.append((user_id, input_id))


@dataclass
class FakeImports:
    existing: dict[str, list[str]] = field(default_factory=dict)

    async def keys_of(self, user_id: str, file_sha256: str) -> list[str]:
        return self.existing.get(file_sha256, [])


@pytest.fixture
def book(tmp_path: Path) -> Path:
    path = tmp_path / "book.pdf"
    path.write_bytes(build_pdf(["He fixes radios by thinking.", "String beans."]))
    return path


def run(book: Path, user_id: str = USER_ID, **ports: Any) -> Any:
    deps = {
        "directory": FakeDirectory(),
        "service": FakeService(),
        "queue": FakeQueue(),
        "imports": FakeImports(),
    }
    deps.update(ports)
    return import_pdf(
        user_id=user_id, pdf_path=book, operator=OPERATOR, now=NOW, **deps
    ), deps


@pytest.mark.asyncio
async def test_the_book_is_ingested_for_the_user_and_one_topic_run_follows(book: Path) -> None:
    coroutine, deps = run(book)
    report = await coroutine

    sha = hashlib.sha256(book.read_bytes()).hexdigest()
    [call] = deps["service"].calls
    assert call["metadata"].user_id == USER_ID
    assert call["metadata"].input_id == f"pdf-import-{sha[:32]}"
    assert call["metadata"].timestamp == NOW
    assert "He fixes radios by thinking." in call["text"]
    assert call["audio_file"] is None
    assert call["provenance"].source == "pdf-import"
    assert dict(call["provenance"].tags) == {"import_operator": OPERATOR, "import_sha256": sha}
    assert deps["queue"].sent == [(USER_ID, f"pdf-import-{sha[:32]}")]
    assert report.chunks == 7
    assert report.file_sha256 == sha


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id",
    ["not-a-uuid", "", "3F1C2A9E-6B7D-4E1A-9C2F-0D5E8B7A6C41", "../../etc"],
)
async def test_a_non_uuid_user_is_refused_before_anything_is_asked_or_written(
    book: Path, user_id: str
) -> None:
    coroutine, deps = run(book, user_id=user_id)

    with pytest.raises(ImportRefused, match="UUID"):
        await coroutine

    assert deps["directory"].asked == []
    assert deps["service"].calls == []
    assert deps["queue"].sent == []


@pytest.mark.asyncio
async def test_an_unknown_user_is_refused_before_any_write(book: Path) -> None:
    stranger = "11111111-2222-4333-8444-555555555555"
    coroutine, deps = run(book, user_id=stranger)

    with pytest.raises(ImportRefused, match="no Supabase user"):
        await coroutine

    assert deps["service"].calls == []
    assert deps["queue"].sent == []


@pytest.mark.asyncio
async def test_a_file_already_imported_for_the_user_is_refused(book: Path) -> None:
    sha = hashlib.sha256(book.read_bytes()).hexdigest()
    coroutine, deps = run(book, imports=FakeImports(existing={sha: ["key-1"]}))

    with pytest.raises(ImportRefused, match="already imported"):
        await coroutine

    assert deps["service"].calls == []
    assert deps["queue"].sent == []
