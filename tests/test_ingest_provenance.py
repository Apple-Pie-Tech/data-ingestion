"""An import's provenance reaches every stored chunk (ADR-0011).

Runs the real IngestionService and the real S3VectorStore, on a fake s3vectors
client, so what is asserted is the payload S3 Vectors would receive.
"""

from __future__ import annotations

from datetime import UTC, datetime
from importlib import import_module

import pytest

from tests.test_ingestion_service import FakeChunker, FakeEmbeddingsClient, make_chunks
from tests.test_vector_store import TEST_SPEC, USER_ID, FakeS3Vectors, make_settings

_ingestion = import_module("app.ingestion")
_schemas = import_module("app.schemas")
_vector_store = import_module("app.vector_store")

IngestionService = _ingestion.IngestionService
Provenance = _ingestion.Provenance
IngestMetadata = _schemas.IngestMetadata
S3VectorStore = _vector_store.S3VectorStore
VectorStoreError = _vector_store.VectorStoreError

SHA = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
OPERATOR = "arn:aws:iam::123456789012:user/operator"


def make_service(fake: FakeS3Vectors) -> IngestionService:
    chunks = make_chunks()
    for chunk in chunks:
        chunk.metadata["target_max_chunk_chars"] = 1400
    settings = make_settings()
    return IngestionService(
        settings,
        chunker=FakeChunker(chunks),
        embeddings=FakeEmbeddingsClient([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
        vector_store=S3VectorStore(settings, client=fake, spec=TEST_SPEC),
    )


def metadata() -> IngestMetadata:
    return IngestMetadata(
        input_id=f"pdf-import-{SHA[:32]}",
        user_id=USER_ID,
        timestamp=datetime(2026, 11, 29, 12, 0, tzinfo=UTC),
    )


@pytest.mark.asyncio
async def test_every_chunk_carries_the_import_source_operator_and_file_hash() -> None:
    fake = FakeS3Vectors()

    result = await make_service(fake).ingest(
        metadata=metadata(),
        text="Two paragraphs of a book.",
        audio_file=None,
        provenance=Provenance(
            source="pdf-import",
            tags={"import_operator": OPERATOR, "import_sha256": SHA},
        ),
    )

    assert result.chunks == 2
    assert len(fake.vectors) == 2
    for vector in fake.vectors:
        assert vector["metadata"]["source"] == "pdf-import"
        assert vector["metadata"]["import_operator"] == OPERATOR
        assert vector["metadata"]["import_sha256"] == SHA


@pytest.mark.asyncio
async def test_without_provenance_a_text_ingest_is_unchanged() -> None:
    fake = FakeS3Vectors()

    await make_service(fake).ingest(metadata=metadata(), text="Some text.", audio_file=None)

    assert {vector["metadata"]["source"] for vector in fake.vectors} == {"text"}
    assert not any("import_sha256" in vector["metadata"] for vector in fake.vectors)


@pytest.mark.asyncio
async def test_a_tag_cannot_overwrite_a_core_payload_key() -> None:
    fake = FakeS3Vectors()

    with pytest.raises(VectorStoreError, match="user_id"):
        await make_service(fake).ingest(
            metadata=metadata(),
            text="Some text.",
            audio_file=None,
            provenance=Provenance(source="pdf-import", tags={"user_id": "someone-else"}),
        )

    assert fake.vectors == []
