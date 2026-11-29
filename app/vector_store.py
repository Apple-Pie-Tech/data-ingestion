from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol, runtime_checkable

_config = import_module("app.config")
_schemas = import_module("app.schemas")
_semantic_chunking = import_module("app.semantic_chunking")
_user_index = import_module("app.user_index")

Settings = _config.Settings
IndexSpec = _user_index.IndexSpec
INDEX_SPEC = _user_index.INDEX_SPEC
index_name = _user_index.index_name
IngestMetadata = _schemas.IngestMetadata
Chunk = _semantic_chunking.Chunk


# Verified against the live service, not just the docs:
#
#   * metadata values must be strings, numbers, booleans or arrays -- a nested
#     object is rejected with ValidationException. The Qdrant payload nested
#     `semantic_chunking`, so those keys are flattened with a prefix.
#   * filterable metadata is capped at 2048 bytes per vector, and `text` alone
#     can exceed that, so `text` and `audio_url` are declared non-filterable on
#     the index.
#   * PutVectors takes at most 500 vectors per call.
#   * PutVectors on an existing key replaces its metadata wholesale; there is no
#     partial update.
MAX_VECTORS_PER_PUT = 500
MAX_FILTERABLE_METADATA_BYTES = 2048

# Declared when an index is created, and NOT changeable afterwards -- AWS
# documents that a non-filterable key cannot be made filterable later. Each
# user's index is created from INDEX_SPEC (app/user_index.py), on their first
# recording.
NON_FILTERABLE_METADATA_KEYS: tuple[str, ...] = INDEX_SPEC.non_filterable


class VectorStoreError(RuntimeError):
    pass


class VectorStoreConfigurationError(VectorStoreError):
    pass


@runtime_checkable
class VectorStoreClient(Protocol):
    async def upsert_chunks(
        self,
        *,
        metadata: IngestMetadata,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        source: str,
        embedding_model: str,
        audio_url: str | None,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> int: ...


@dataclass(frozen=True)
class _VectorStoreConfig:
    bucket: str
    spec: IndexSpec

    @property
    def dimension(self) -> int:
        return self.spec.dimension


class S3VectorStore:
    """Writes story chunks into the owning user's S3 Vectors index (ADR-0003).

    The index is named by app/user_index.py from ``metadata.user_id``, which
    app/main.py has already checked against the verified token. It is created
    here on the user's first recording: the write goes first, and only a
    NotFoundException leads to CreateIndex (an "already exists" answer counts
    as success, for two first recordings racing) and one retry. An existing
    user pays nothing extra, so there is no "exists" cache to keep.

    boto3 is synchronous, so calls hop to a worker thread, matching
    app/embeddings.py and app/audio_storage.py.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        spec: IndexSpec = INDEX_SPEC,
    ) -> None:
        if not settings.s3_vector_bucket:
            raise VectorStoreConfigurationError("S3_VECTOR_BUCKET is required")
        if settings.embedding_dim != spec.dimension:
            # Every user's index is created at the spec's width, so a model
            # that embeds at another width could never write to one.
            raise VectorStoreConfigurationError(
                f"EMBEDDING_DIM is {settings.embedding_dim} but user indexes are "
                f"created with dimension {spec.dimension}"
            )

        self._config = _VectorStoreConfig(bucket=settings.s3_vector_bucket, spec=spec)
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            boto3 = import_module("boto3")
            self._client = boto3.client("s3vectors", region_name=settings.aws_region)

    async def aclose(self) -> None:
        if not self._owns_client:
            return

        close = getattr(self._client, "close", None)
        if close is None:
            return
        await asyncio.to_thread(close)

    async def upsert_chunks(
        self,
        *,
        metadata: IngestMetadata,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        source: str,
        embedding_model: str,
        audio_url: str | None,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                "chunk and embedding count mismatch: "
                f"{len(chunks)} chunks, {len(embeddings)} embeddings"
            )

        try:
            index = index_name(metadata.user_id)
        except ValueError as exc:
            raise VectorStoreError(f"cannot name the user's index: {exc}") from exc

        vectors = self._build_vectors(
            metadata=metadata,
            chunks=chunks,
            embeddings=embeddings,
            source=source,
            embedding_model=embedding_model,
            audio_url=audio_url,
            extra_metadata=extra_metadata or {},
        )

        if not vectors:
            return 0

        for batch in _batched(vectors, MAX_VECTORS_PER_PUT):
            await self._put_creating_index(index, batch)

        return len(vectors)

    async def _put_creating_index(self, index: str, batch: list[dict[str, Any]]) -> None:
        try:
            await self._put(index, batch)
            return
        except _IndexNotFound:
            pass

        await self._create_index(index)
        await self._put(index, batch)

    async def _put(self, index: str, batch: list[dict[str, Any]]) -> None:
        try:
            await asyncio.to_thread(
                self._client.put_vectors,
                vectorBucketName=self._config.bucket,
                indexName=index,
                vectors=batch,
            )
        except Exception as exc:
            if _error_code(exc) == "NotFoundException":
                raise _IndexNotFound(index) from exc
            raise VectorStoreError(f"S3 Vectors put_vectors failed: {exc}") from exc

    async def _create_index(self, index: str) -> None:
        spec = self._config.spec
        try:
            await asyncio.to_thread(
                self._client.create_index,
                vectorBucketName=self._config.bucket,
                indexName=index,
                dataType=spec.data_type,
                dimension=spec.dimension,
                distanceMetric=spec.metric,
                metadataConfiguration={"nonFilterableMetadataKeys": list(spec.non_filterable)},
            )
        except Exception as exc:
            if _error_code(exc) == "ConflictException":
                return
            raise VectorStoreError(f"S3 Vectors create_index failed: {exc}") from exc

    def _build_vectors(
        self,
        *,
        metadata: IngestMetadata,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        source: str,
        embedding_model: str,
        audio_url: str | None,
        extra_metadata: Mapping[str, str],
    ) -> list[dict[str, Any]]:
        vectors: list[dict[str, Any]] = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            actual_dimension = len(embedding)
            if actual_dimension != self._config.dimension:
                raise VectorStoreError(
                    "embedding dimension mismatch for chunk "
                    f"{chunk.chunk_index}: expected {self._config.dimension}, "
                    f"got {actual_dimension}"
                )

            chunk_metadata: dict[str, Any] = {
                "input_id": metadata.input_id,
                "user_id": metadata.user_id,
                "timestamp": metadata.timestamp.isoformat(),
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "source": source,
                "embedding_model": embedding_model,
                # Flattened: S3 Vectors rejects a nested object outright.
                "semantic_chunking_break_threshold": _get_required_chunk_metadata(
                    chunk.metadata,
                    "similarity_threshold",
                ),
                "semantic_chunking_overlap_sentences": _get_required_chunk_metadata(
                    chunk.metadata,
                    "overlap_sentences",
                ),
                "target_max_chunk_chars": _get_required_chunk_metadata(
                    chunk.metadata,
                    "target_max_chunk_chars",
                ),
            }
            if audio_url is not None:
                chunk_metadata["audio_url"] = audio_url
            # Provenance tags (an import's operator and file hash) sit beside the
            # core keys and may never replace one: a tag named user_id would
            # misattribute the chunk.
            clashing = sorted(set(extra_metadata) & set(chunk_metadata))
            if clashing:
                raise VectorStoreError(f"extra metadata may not overwrite {clashing}")
            chunk_metadata.update(extra_metadata)

            validate_filterable_metadata_size(chunk_metadata, label=f"chunk {chunk.chunk_index}")

            vectors.append(
                {
                    # Keys are plain strings in S3 Vectors, so the uuid5 is no
                    # longer forced by the backend. It is kept because it is the
                    # dedupe contract: re-ingesting an input_id must overwrite
                    # its chunks rather than accumulate duplicates. The admin
                    # PDF import's input ids (`pdf-import-<sha256>`) keep its
                    # keys apart from recordings'.
                    "key": str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"{metadata.input_id}:{chunk.chunk_index}",
                        )
                    ),
                    "data": {"float32": [float(value) for value in embedding]},
                    "metadata": chunk_metadata,
                }
            )

        return vectors


def validate_filterable_metadata_size(metadata: dict[str, Any], *, label: str) -> None:
    """Fail with a readable message before S3 Vectors returns a 400.

    Filterable metadata is capped at 2048 bytes per vector. The cap is easy to
    breach by accident -- a long LLM-written cluster theme is enough -- and the
    service's own error names neither the limit's cause nor the offending keys.
    """
    filterable = {
        key: value
        for key, value in metadata.items()
        if key not in NON_FILTERABLE_METADATA_KEYS
    }
    size = len(json.dumps(filterable, separators=(",", ":")).encode("utf-8"))
    if size > MAX_FILTERABLE_METADATA_BYTES:
        raise VectorStoreError(
            f"filterable metadata for {label} is {size} bytes, over the "
            f"{MAX_FILTERABLE_METADATA_BYTES}-byte S3 Vectors limit; "
            f"keys: {sorted(filterable)}"
        )


class _IndexNotFound(VectorStoreError):
    """The user's index does not exist yet: their first recording."""


def _error_code(exc: BaseException) -> str | None:
    """botocore's error code, read by shape so a test double can raise one too."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    error = response.get("Error")
    if not isinstance(error, dict):
        return None
    code = error.get("Code")
    return code if isinstance(code, str) else None


def _batched(items: list[Any], size: int) -> list[list[Any]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def _get_required_chunk_metadata(metadata: dict[str, object], key: str) -> object:
    if key not in metadata:
        raise VectorStoreError(f"semantic chunk metadata missing required key: {key}")

    return metadata[key]
