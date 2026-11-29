"""Admin-only PDF import into an existing user's private data (ADR-0011).

Not part of the deployed service: ``pypdf`` lives in the optional ``import``
dependency group, which the Lambda image never installs, and is imported only
when a PDF is read.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

_ingestion = import_module("app.ingestion")
_schemas = import_module("app.schemas")
_user_index = import_module("app.user_index")

Provenance = _ingestion.Provenance
IngestMetadata = _schemas.IngestMetadata
require_uuid = _user_index.require_uuid

SOURCE = "pdf-import"
INPUT_ID_PREFIX = "pdf-import-"


class ImportRefused(RuntimeError):
    """The import was refused before anything was written."""


class UserDirectory(Protocol):
    def exists(self, user_id: str) -> bool: ...


class Ingestion(Protocol):
    async def ingest(self, **kwargs: Any) -> Any: ...


class TopicRuns(Protocol):
    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None: ...


class ImportLedger(Protocol):
    async def keys_of(self, user_id: str, file_sha256: str) -> list[str]: ...


@dataclass(frozen=True)
class ImportReport:
    user_id: str
    input_id: str
    file_sha256: str
    chunks: int


def input_id_for(file_sha256: str) -> str:
    return INPUT_ID_PREFIX + file_sha256[:32]


async def import_pdf(
    *,
    user_id: str,
    pdf_path: Path,
    operator: str,
    now: datetime,
    directory: UserDirectory,
    service: Ingestion,
    queue: TopicRuns,
    imports: ImportLedger,
) -> ImportReport:
    """Put a PDF's chunks into the user's index, then ask for one topic run.

    Every refusal happens before the first write: the id must be a canonical
    UUID, a Supabase user must have it, and this file must not already be in
    that user's index (re-chunking could leave stale chunks behind, so a
    re-import is a delete and an import).
    """
    try:
        require_uuid(user_id)
    except ValueError as exc:
        raise ImportRefused(f"--user must be a canonical lowercase UUID: {exc}") from exc
    if not directory.exists(user_id):
        raise ImportRefused(f"no Supabase user has id {user_id}")

    file_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    if await imports.keys_of(user_id, file_sha256):
        raise ImportRefused(
            f"{pdf_path.name} (sha256 {file_sha256}) is already imported for this user; "
            "delete it first to re-import"
        )
    text = extract_pdf_text(pdf_path)

    input_id = input_id_for(file_sha256)
    result = await service.ingest(
        metadata=IngestMetadata(input_id=input_id, user_id=user_id, timestamp=now),
        text=text,
        audio_file=None,
        provenance=Provenance(
            source=SOURCE,
            tags={"import_operator": operator, "import_sha256": file_sha256},
        ),
    )
    # One run for the whole book, after every chunk is stored (ADR-0006).
    await queue.enqueue_topic_run(user_id=user_id, input_id=input_id)
    return ImportReport(
        user_id=user_id, input_id=input_id, file_sha256=file_sha256, chunks=result.chunks
    )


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
