from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import Literal, Protocol

_config = import_module("app.config")
_audio_storage = import_module("app.audio_storage")
_embeddings = import_module("app.embeddings")
_memory_records = import_module("app.memory_records")
_schemas = import_module("app.schemas")
_semantic_chunking = import_module("app.semantic_chunking")
_transcription = import_module("app.transcription")
_vector_store = import_module("app.vector_store")

Settings = _config.Settings
AudioStorageClient = _audio_storage.AudioStorageClient
AudioStorageError = _audio_storage.AudioStorageError
S3AudioStorage = _audio_storage.S3AudioStorage
StoredAudio = _audio_storage.StoredAudio
EmbeddingClient = _embeddings.EmbeddingClient
EmbeddingError = _embeddings.EmbeddingError
MemoryRecord = _memory_records.MemoryRecord
utc_now = _memory_records.utc_now
IngestMetadata = _schemas.IngestMetadata
IngestResult = _schemas.IngestResult
Chunk = _semantic_chunking.Chunk
SemanticChunkerAdapter = _semantic_chunking.SemanticChunkerAdapter
normalize_text = _semantic_chunking.normalize_text
GradiumTranscriber = _transcription.GradiumTranscriber
TranscriptionClient = _transcription.TranscriptionClient
TranscriptionError = _transcription.TranscriptionError
S3VectorStore = _vector_store.S3VectorStore
VectorStoreClient = _vector_store.VectorStoreClient
VectorStoreError = _vector_store.VectorStoreError

logger = logging.getLogger(__name__)


class Chunker(Protocol):
    def chunk(self, text: str) -> list[Chunk]: ...


class EmbeddingsClient(Protocol):
    @property
    def model_name(self) -> str: ...

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class AudioFile:
    content: bytes
    filename: str | None = None
    content_type: str | None = None


@dataclass(frozen=True)
class Provenance:
    """Where an ingest came from, when it is not a user's own recording.

    The admin PDF import (app/cli/import_pdf.py, ADR-0011) stores its chunks as
    ``source=pdf-import`` with the operator and the file hash as extra payload
    keys, so an import can be listed and deleted by those tags. ``POST /ingest``
    never passes one: its source stays ``text`` or ``audio``.
    """

    source: str
    tags: Mapping[str, str] = field(default_factory=dict)


class IngestionValidationError(ValueError):
    pass


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        *,
        transcriber: TranscriptionClient | None = None,
        chunker: Chunker | None = None,
        embeddings: EmbeddingsClient | None = None,
        vector_store: VectorStoreClient | None = None,
        audio_storage: AudioStorageClient | None = None,
    ) -> None:
        self._settings = settings
        self._audio_storage = audio_storage
        self._transcriber = transcriber
        self._chunker = chunker
        self._embeddings = embeddings
        self._vector_store = vector_store

    async def aclose(self) -> None:
        for resource in (
            self._audio_storage,
            self._transcriber,
            self._chunker,
            self._embeddings,
            self._vector_store,
        ):
            await self._close_resource(resource)

    async def ingest(
        self,
        *,
        metadata: IngestMetadata,
        text: str | None,
        audio_file: AudioFile | None,
        provenance: Provenance | None = None,
    ) -> IngestResult:
        stored_audio = await self._store_audio_if_needed(
            metadata=metadata, text=text, audio_file=audio_file
        )
        # Written before any processing, and required: if it cannot be written
        # the request fails and the client still holds the recording to retry.
        # From here on the upload is never deleted (app/memory_records.py).
        record = await self._open_record(
            metadata=metadata,
            text=text,
            audio_file=audio_file,
            stored_audio=stored_audio,
            source=provenance.source if provenance is not None else None,
        )
        transcript: str | None = None
        try:
            transcript, source = await self._resolve_transcript(text=text, audio_file=audio_file)

            chunks = self._get_chunker().chunk(transcript)
            if not chunks:
                raise RuntimeError("semantic chunking produced no chunks")

            embeddings = await self._embed_chunks(chunks)
            indexed_chunks = await self._upsert_chunks(
                metadata=metadata,
                chunks=chunks,
                embeddings=embeddings,
                source=provenance.source if provenance is not None else source,
                audio_url=stored_audio.url if stored_audio is not None else None,
                extra_metadata=dict(provenance.tags) if provenance is not None else None,
            )

            if indexed_chunks != len(chunks):
                raise VectorStoreError(
                    "vector store acknowledged an unexpected number of indexed chunks"
                )
        except Exception as exc:
            if record is not None:
                await self._update_record(
                    record.advanced("failed", transcript=transcript, error=_describe_failure(exc))
                )
            raise

        if record is not None:
            await self._update_record(
                record.advanced("indexed", transcript=transcript, chunks=indexed_chunks, error=None)
            )
        return IngestResult(
            input_id=metadata.input_id,
            status="indexed",
            chunks=indexed_chunks,
            audio_url=stored_audio.url if stored_audio is not None else None,
        )

    async def _open_record(
        self,
        *,
        metadata: IngestMetadata,
        text: str | None,
        audio_file: AudioFile | None,
        stored_audio: StoredAudio | None,
        source: str | None,
    ) -> MemoryRecord | None:
        if not self._settings.audio_storage_enabled:
            return None

        normalized_text = normalize_text(text or "")
        now = utc_now()
        record = MemoryRecord(
            input_id=metadata.input_id,
            user_id=metadata.user_id,
            timestamp=metadata.timestamp.isoformat(),
            status="received",
            source=source or ("text" if normalized_text else "audio"),
            received_at=now,
            updated_at=now,
            audio_key=stored_audio.object_key if stored_audio is not None else None,
            audio_filename=audio_file.filename if stored_audio is not None and audio_file else None,
            audio_content_type=(
                audio_file.content_type if stored_audio is not None and audio_file else None
            ),
            transcript=normalized_text or None,
        )
        try:
            await self._get_audio_storage().save_record(record)
        except AudioStorageError:
            raise
        except Exception as exc:
            raise AudioStorageError("memory record could not be stored") from exc
        return record

    async def _update_record(self, record: MemoryRecord) -> None:
        """Best effort: the memory is already safe in the record written first."""
        try:
            await self._get_audio_storage().save_record(record)
        except Exception:
            logger.exception(
                "memory_record_update_failed input_id=%s status=%s",
                record.input_id,
                record.status,
            )

    async def _store_audio_if_needed(
        self,
        *,
        metadata: IngestMetadata,
        text: str | None,
        audio_file: AudioFile | None,
    ) -> StoredAudio | None:
        normalized_text = normalize_text(text or "")
        if normalized_text:
            return None

        if audio_file is None or not audio_file.content:
            return None

        if not self._settings.audio_storage_enabled:
            return None

        try:
            return await self._get_audio_storage().store_audio(
                audio_file.content,
                user_id=metadata.user_id,
                input_id=metadata.input_id,
                filename=audio_file.filename,
                content_type=audio_file.content_type,
            )
        except AudioStorageError:
            raise
        except Exception as exc:
            raise AudioStorageError("audio storage request failed") from exc

    async def _resolve_transcript(
        self,
        *,
        text: str | None,
        audio_file: AudioFile | None,
    ) -> tuple[str, Literal["text", "audio"]]:
        normalized_text = normalize_text(text or "")
        if normalized_text:
            return normalized_text, "text"

        if audio_file is None or not audio_file.content:
            raise IngestionValidationError("text or audio required")

        try:
            transcript = await self._get_transcriber().transcribe(
                audio_file.content,
                filename=audio_file.filename,
                content_type=audio_file.content_type,
            )
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError("transcription request failed") from exc

        normalized_transcript = normalize_text(transcript)
        if not normalized_transcript:
            raise IngestionValidationError("transcript must not be empty")

        return normalized_transcript, "audio"

    async def _embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        try:
            return await self._get_embeddings().embed_texts([chunk.text for chunk in chunks])
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("embedding request failed") from exc

    async def _upsert_chunks(
        self,
        *,
        metadata: IngestMetadata,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        source: str,
        audio_url: str | None,
        extra_metadata: dict[str, str] | None,
    ) -> int:
        try:
            return await self._get_vector_store().upsert_chunks(
                metadata=metadata,
                chunks=chunks,
                embeddings=embeddings,
                source=source,
                embedding_model=self._get_embeddings().model_name,
                audio_url=audio_url,
                extra_metadata=extra_metadata,
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("vector store unavailable") from exc

    def _get_transcriber(self) -> TranscriptionClient:
        if self._transcriber is None:
            self._transcriber = GradiumTranscriber(self._settings)
        return self._transcriber

    def _get_audio_storage(self) -> AudioStorageClient:
        if self._audio_storage is None:
            self._audio_storage = S3AudioStorage(self._settings)
        return self._audio_storage

    def _get_chunker(self) -> Chunker:
        if self._chunker is None:
            self._chunker = SemanticChunkerAdapter(self._settings)
        return self._chunker

    def _get_embeddings(self) -> EmbeddingsClient:
        if self._embeddings is None:
            self._embeddings = EmbeddingClient(self._settings)
        return self._embeddings

    def _get_vector_store(self) -> VectorStoreClient:
        if self._vector_store is None:
            self._vector_store = S3VectorStore(self._settings)
        return self._vector_store

    async def _close_resource(self, resource: object | None) -> None:
        if resource is None:
            return

        close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
        if close is None:
            return

        result = close()
        if inspect.isawaitable(result):
            await result


def _describe_failure(exc: BaseException) -> str:
    """Which stage failed and why, for the record (operators read it; users never do)."""
    return f"{type(exc).__name__}: {exc}"[:500]
