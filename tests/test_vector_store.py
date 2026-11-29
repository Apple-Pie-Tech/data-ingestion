from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import import_module
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest

_config = import_module("app.config")
_schemas = import_module("app.schemas")
_semantic_chunking = import_module("app.semantic_chunking")
_vector_store = import_module("app.vector_store")

Settings = _config.Settings
IngestMetadata = _schemas.IngestMetadata
Chunk = _semantic_chunking.Chunk
S3VectorStore = _vector_store.S3VectorStore
VectorStoreError = _vector_store.VectorStoreError
VectorStoreConfigurationError = _vector_store.VectorStoreConfigurationError
MAX_VECTORS_PER_PUT = _vector_store.MAX_VECTORS_PER_PUT
NON_FILTERABLE_METADATA_KEYS = _vector_store.NON_FILTERABLE_METADATA_KEYS
_user_index = import_module("app.user_index")
IndexSpec = _user_index.IndexSpec
index_name = _user_index.index_name


USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
USER_INDEX = index_name(USER_ID)
# A narrow spec so the tests can use 4-wide vectors; the real one is 1536.
TEST_SPEC = IndexSpec(
    dimension=4,
    metric="cosine",
    non_filterable=("text", "audio_url", "clustering_description"),
)


def make_settings(*, embedding_dim: int = 4, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "s3_vector_bucket": "applepie-vectors",
        "aws_region": "us-east-1",
        "embedding_dim": embedding_dim,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_store(fake: Any, **settings: Any) -> Any:
    return S3VectorStore(make_settings(**settings), client=fake, spec=TEST_SPEC)


def make_metadata(user_id: str = USER_ID) -> IngestMetadata:
    return IngestMetadata(
        input_id="sample-input-001",
        user_id=user_id,
        timestamp=datetime(2025, 5, 1, 12, 30, tzinfo=UTC),
    )


def make_chunks() -> list[Chunk]:
    return [
        Chunk(
            text="We peeled the apples and dusted them with cinnamon.",
            chunk_index=0,
            metadata={
                "similarity_threshold": 0.72,
                "overlap_sentences": 1,
                "target_max_chunk_chars": 1400,
            },
        ),
        Chunk(
            text="Then we measured vector recall against the story archive.",
            chunk_index=1,
            metadata={
                "similarity_threshold": 0.72,
                "overlap_sentences": 1,
                "target_max_chunk_chars": 1400,
            },
        ),
    ]


class FakeClientError(Exception):
    """Shaped like botocore's ClientError: the error code is in `response`."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code, "Message": code}}


@dataclass
class FakeS3Vectors:
    """Stands in for boto3's s3vectors client.

    Mirrors the behaviour probed against the live service: put_vectors into an
    index that does not exist raises NotFoundException, and create_index on an
    existing name raises ConflictException.
    """

    existing_indexes: set[str] = field(default_factory=lambda: {USER_INDEX})
    put_error: Exception | None = None
    create_error: Exception | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    puts: list[list[dict[str, Any]]] = field(default_factory=list)

    def put_vectors(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("put_vectors", kwargs))
        if self.put_error is not None:
            raise self.put_error
        if kwargs["indexName"] not in self.existing_indexes:
            raise FakeClientError("NotFoundException")
        self.puts.append(kwargs["vectors"])
        return {}

    def create_index(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("create_index", kwargs))
        if self.create_error is not None:
            raise self.create_error
        if kwargs["indexName"] in self.existing_indexes:
            raise FakeClientError("ConflictException")
        self.existing_indexes.add(kwargs["indexName"])
        return {}

    @property
    def vectors(self) -> list[dict[str, Any]]:
        return [vector for batch in self.puts for vector in batch]


async def upsert_one(store: Any, metadata: IngestMetadata | None = None) -> int:
    return await store.upsert_chunks(
        metadata=metadata or make_metadata(),
        chunks=make_chunks()[:1],
        embeddings=[[0.1, 0.2, 0.3, 0.4]],
        source="text",
        embedding_model="cohere.embed-v4:0",
        audio_url=None,
    )


def test_missing_bucket_is_a_configuration_error() -> None:
    with pytest.raises(VectorStoreConfigurationError, match="S3_VECTOR_BUCKET"):
        make_store(FakeS3Vectors(), s3_vector_bucket=None)


@pytest.mark.asyncio
async def test_deterministic_keys_and_flat_metadata_for_upserted_chunks() -> None:
    """S3 Vectors rejects nested metadata, so the Qdrant payload is flattened.

    Proven live: `Metadata values must be strings, numbers, booleans, or arrays`.
    """
    fake = FakeS3Vectors()
    store = make_store(fake)

    upserted = await store.upsert_chunks(
        metadata=make_metadata(),
        chunks=make_chunks(),
        embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        source="text",
        embedding_model="cohere.embed-v4:0",
        audio_url=None,
    )

    assert upserted == 2
    assert [vector["key"] for vector in fake.vectors] == [
        str(uuid5(NAMESPACE_URL, "sample-input-001:0")),
        str(uuid5(NAMESPACE_URL, "sample-input-001:1")),
    ]
    assert fake.vectors[0]["data"] == {"float32": [0.1, 0.2, 0.3, 0.4]}
    assert fake.vectors[0]["metadata"] == {
        "input_id": "sample-input-001",
        "user_id": USER_ID,
        "timestamp": "2025-05-01T12:30:00+00:00",
        "chunk_index": 0,
        "text": "We peeled the apples and dusted them with cinnamon.",
        "source": "text",
        "embedding_model": "cohere.embed-v4:0",
        "semantic_chunking_break_threshold": 0.72,
        "semantic_chunking_overlap_sentences": 1,
        "target_max_chunk_chars": 1400,
    }


@pytest.mark.asyncio
async def test_no_metadata_value_is_a_nested_object() -> None:
    """The constraint that forced the flattening, asserted structurally."""
    fake = FakeS3Vectors()
    store = make_store(fake)

    await store.upsert_chunks(
        metadata=make_metadata(),
        chunks=make_chunks(),
        embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        source="text",
        embedding_model="cohere.embed-v4:0",
        audio_url="https://applepie-audio.s3.us-east-1.amazonaws.com/audio/x/source.wav",
    )

    for vector in fake.vectors:
        for key, value in vector["metadata"].items():
            assert not isinstance(value, dict), f"{key} is a nested object"
            assert isinstance(value, str | int | float | bool | list), f"{key} is {type(value)}"


@pytest.mark.asyncio
async def test_no_credential_shaped_keys_reach_the_payload() -> None:
    fake = FakeS3Vectors()
    store = make_store(fake)

    await store.upsert_chunks(
        metadata=make_metadata(),
        chunks=make_chunks()[:1],
        embeddings=[[0.1, 0.2, 0.3, 0.4]],
        source="text",
        embedding_model="cohere.embed-v4:0",
        audio_url=None,
    )

    metadata = fake.vectors[0]["metadata"]
    assert not {"api_key", "token", "secret", "password"} & set(metadata)


def test_embedding_dim_must_match_the_index_spec() -> None:
    """Every user's index is created from one spec; a different width can't write."""
    with pytest.raises(VectorStoreConfigurationError, match="EMBEDDING_DIM"):
        make_store(FakeS3Vectors(), embedding_dim=3)


@pytest.mark.asyncio
async def test_chunks_are_written_to_the_users_own_index() -> None:
    fake = FakeS3Vectors()
    store = make_store(fake)

    await upsert_one(store)

    assert [kwargs["indexName"] for name, kwargs in fake.calls] == [USER_INDEX]
    assert fake.calls[0][1]["vectorBucketName"] == "applepie-vectors"


@pytest.mark.asyncio
async def test_two_users_never_share_an_index() -> None:
    other = "0b6f3e1d-2c4a-4f5b-8e9d-7a1c3b5d9e20"
    fake = FakeS3Vectors(existing_indexes={USER_INDEX, index_name(other)})
    store = make_store(fake)

    await upsert_one(store, make_metadata(USER_ID))
    await upsert_one(store, make_metadata(other))

    assert [kwargs["indexName"] for _, kwargs in fake.calls] == [
        USER_INDEX,
        index_name(other),
    ]


@pytest.mark.asyncio
async def test_a_first_recording_creates_the_users_index_then_writes() -> None:
    fake = FakeS3Vectors(existing_indexes=set())
    store = make_store(fake)

    assert await upsert_one(store) == 1

    assert [name for name, _ in fake.calls] == ["put_vectors", "create_index", "put_vectors"]
    assert fake.calls[1][1] == {
        "vectorBucketName": "applepie-vectors",
        "indexName": USER_INDEX,
        "dataType": "float32",
        "dimension": 4,
        "distanceMetric": "cosine",
        "metadataConfiguration": {
            "nonFilterableMetadataKeys": ["text", "audio_url", "clustering_description"]
        },
    }
    assert len(fake.vectors) == 1


@pytest.mark.asyncio
async def test_an_index_created_concurrently_counts_as_created() -> None:
    """Two first recordings race: the loser's ConflictException is success."""
    fake = FakeS3Vectors(existing_indexes=set())
    real_put = fake.put_vectors
    state = {"first": True}

    def put_racing(**kwargs: Any) -> dict[str, Any]:
        if state["first"]:
            state["first"] = False
            # The other request creates the index between our put and create.
            fake.existing_indexes.add(kwargs["indexName"])
            raise FakeClientError("NotFoundException")
        return real_put(**kwargs)

    fake.put_vectors = put_racing  # type: ignore[method-assign]
    store = make_store(fake)

    assert await upsert_one(store) == 1
    assert len(fake.vectors) == 1


@pytest.mark.asyncio
async def test_a_failed_index_creation_is_a_vector_store_error() -> None:
    fake = FakeS3Vectors(
        existing_indexes=set(), create_error=FakeClientError("ServiceQuotaExceededException")
    )
    store = make_store(fake)

    with pytest.raises(VectorStoreError, match="create_index failed"):
        await upsert_one(store)
    assert fake.puts == []


@pytest.mark.asyncio
async def test_a_non_uuid_user_id_never_reaches_the_store() -> None:
    fake = FakeS3Vectors()
    store = make_store(fake)

    with pytest.raises(VectorStoreError, match="UUID"):
        await upsert_one(store, make_metadata("user-123"))
    assert fake.calls == []


@pytest.mark.asyncio
async def test_audio_url_is_stored_on_every_chunk_of_an_audio_ingest() -> None:
    audio_url = (
        "https://applepie-audio.s3.us-east-1.amazonaws.com/audio/sample-input-001/source.wav"
    )
    fake = FakeS3Vectors()
    store = make_store(fake)

    await store.upsert_chunks(
        metadata=make_metadata(),
        chunks=make_chunks(),
        embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        source="audio",
        embedding_model="cohere.embed-v4:0",
        audio_url=audio_url,
    )

    assert all(vector["metadata"]["audio_url"] == audio_url for vector in fake.vectors)


@pytest.mark.asyncio
async def test_long_inputs_are_split_across_put_vectors_calls() -> None:
    """PutVectors accepts at most 500 vectors; a long document exceeds that."""
    count = MAX_VECTORS_PER_PUT + 7
    chunks = [
        Chunk(
            text=f"chunk {index}",
            chunk_index=index,
            metadata={
                "similarity_threshold": 0.72,
                "overlap_sentences": 1,
                "target_max_chunk_chars": 1400,
            },
        )
        for index in range(count)
    ]
    fake = FakeS3Vectors()
    store = make_store(fake)

    upserted = await store.upsert_chunks(
        metadata=make_metadata(),
        chunks=chunks,
        embeddings=[[0.1, 0.2, 0.3, 0.4]] * count,
        source="text",
        embedding_model="cohere.embed-v4:0",
        audio_url=None,
    )

    assert upserted == count
    assert [len(batch) for batch in fake.puts] == [MAX_VECTORS_PER_PUT, 7]
    # Every chunk reaches the index exactly once, in order.
    assert [vector["metadata"]["chunk_index"] for vector in fake.vectors] == list(range(count))


@pytest.mark.asyncio
async def test_chunk_and_embedding_count_mismatch_is_rejected() -> None:
    store = make_store(FakeS3Vectors())

    with pytest.raises(VectorStoreError, match="count mismatch"):
        await store.upsert_chunks(
            metadata=make_metadata(),
            chunks=make_chunks(),
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
            source="text",
            embedding_model="cohere.embed-v4:0",
            audio_url=None,
        )


@pytest.mark.asyncio
async def test_per_chunk_dimension_mismatch_names_the_chunk() -> None:
    fake = FakeS3Vectors()
    store = make_store(fake)

    with pytest.raises(VectorStoreError, match="chunk 1"):
        await store.upsert_chunks(
            metadata=make_metadata(),
            chunks=make_chunks(),
            embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6]],
            source="text",
            embedding_model="cohere.embed-v4:0",
            audio_url=None,
        )

    assert fake.puts == []


@pytest.mark.asyncio
async def test_a_transport_failure_is_wrapped_as_a_vector_store_error() -> None:
    """app/main.py maps VectorStoreError to a 503; a raw ClientError is a 500."""
    fake = FakeS3Vectors(put_error=RuntimeError("ThrottlingException"))
    store = make_store(fake)

    with pytest.raises(VectorStoreError, match="put_vectors failed"):
        await store.upsert_chunks(
            metadata=make_metadata(),
            chunks=make_chunks()[:1],
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
            source="text",
            embedding_model="cohere.embed-v4:0",
            audio_url=None,
        )


@pytest.mark.asyncio
async def test_oversized_filterable_metadata_fails_with_a_readable_error() -> None:
    """Filterable metadata is capped at 2048 bytes, proven live.

    `text` is exempt because the index declares it non-filterable, which is the
    only reason a 1400-character chunk fits at all. A long value in any other
    key must name the limit instead of surfacing a bare 400.
    """
    fake = FakeS3Vectors()
    store = make_store(fake)
    chunk = Chunk(
        text="x" * 5000,
        chunk_index=0,
        metadata={
            "similarity_threshold": 0.72,
            "overlap_sentences": 1,
            "target_max_chunk_chars": 1400,
        },
    )

    # The oversized `text` alone must NOT trip the guard.
    await store.upsert_chunks(
        metadata=make_metadata(),
        chunks=[chunk],
        embeddings=[[0.1, 0.2, 0.3, 0.4]],
        source="text",
        embedding_model="cohere.embed-v4:0",
        audio_url=None,
    )
    assert len(fake.vectors) == 1

    with pytest.raises(VectorStoreError, match="2048-byte"):
        await store.upsert_chunks(
            metadata=make_metadata(),
            chunks=[chunk],
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
            source="text",
            embedding_model="m" * 3000,
            audio_url=None,
        )


def test_text_and_audio_url_are_declared_non_filterable() -> None:
    """These names are frozen at index creation and cannot be changed later.

    Every user's index is created from this list, so changing it means
    rebuilding every index and re-embedding every user's chunks.
    """
    assert "text" in NON_FILTERABLE_METADATA_KEYS
    assert "audio_url" in NON_FILTERABLE_METADATA_KEYS
    assert len(NON_FILTERABLE_METADATA_KEYS) <= 10


@pytest.mark.asyncio
async def test_metadata_is_json_serialisable() -> None:
    """botocore serialises the metadata document; a stray type fails at runtime."""
    fake = FakeS3Vectors()
    store = make_store(fake)

    await store.upsert_chunks(
        metadata=make_metadata(),
        chunks=make_chunks()[:1],
        embeddings=[[0.1, 0.2, 0.3, 0.4]],
        source="text",
        embedding_model="cohere.embed-v4:0",
        audio_url=None,
    )

    json.dumps(fake.vectors[0]["metadata"])
