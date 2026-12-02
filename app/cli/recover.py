"""Operator tool: list a user's kept memories, reprocess them, rebuild their map.

    uv run --frozen recover --stack dev --user <uuid> --list
    uv run --frozen recover --stack dev --user <uuid> --reprocess            # failed + stuck
    uv run --frozen recover --stack dev --user <uuid> --reprocess --all      # every memory
    uv run --frozen recover --stack dev --user <uuid> --reprocess --input-id <id>
    uv run --frozen recover --stack dev --user <uuid> --rebuild-map

Ingest keeps every upload and writes a record beside it (app/memory_records.py).
``--reprocess`` runs a memory through the same pipeline as ``POST /ingest`` again:
from its kept audio when it has some (transcribed afresh), otherwise from the
text in its record. Chunk keys derive from the input_id, so the memory's chunks
are overwritten in place; chunks past the new count are deleted. One topic run
follows. ``--rebuild-map`` only asks for a topic run: clustering reads the
user's whole index, so a fixed labeling service rebuilds the map from it.

AWS work happens in the stack's import role (``applepie-<stack>-pdf-import``,
infrastructure/aws/pdf_import.tf), like ``import-pdf``. The deployed ingest
function's environment supplies the same settings (buckets, Gradium), read
with the operator's own credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import import_module
from typing import Any, Protocol

_audio_storage = import_module("app.audio_storage")
_config = import_module("app.config")
_embeddings = import_module("app.embeddings")
_import_pdf = import_module("app.cli.import_pdf")
_ingestion = import_module("app.ingestion")
_memory_records = import_module("app.memory_records")
_schemas = import_module("app.schemas")
_secrets = import_module("app.secrets")
_semantic_chunking = import_module("app.semantic_chunking")
_transcription = import_module("app.transcription")
_user_index = import_module("app.user_index")
_vector_store = import_module("app.vector_store")

AudioFile = _ingestion.AudioFile
IngestMetadata = _schemas.IngestMetadata
MemoryRecord = _memory_records.MemoryRecord
ImportRefused = _import_pdf.ImportRefused

REGION = _import_pdf.REGION


class Records(Protocol):
    async def list_records(self, user_id: str) -> list[Any]: ...

    async def read_object(self, object_key: str) -> bytes: ...


class Ingestion(Protocol):
    async def ingest(self, **kwargs: Any) -> Any: ...


class TopicRuns(Protocol):
    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None: ...


class ChunkDeleter(Protocol):
    async def delete_keys(self, user_id: str, keys: list[str]) -> None: ...


@dataclass(frozen=True)
class Outcome:
    input_id: str
    ok: bool
    detail: str


def chunk_key(input_id: str, chunk_index: int) -> str:
    """The key ingest gives a chunk (app/vector_store.py)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{input_id}:{chunk_index}"))


def select(records: list[Any], *, everything: bool, input_id: str | None) -> list[Any]:
    if input_id is not None:
        return [r for r in records if r.input_id == input_id]
    if everything:
        return list(records)
    # "received" is a memory whose request never finished: the Lambda timed out
    # or died between the first record write and the last.
    return [r for r in records if r.status != "indexed"]


async def reprocess(
    records: list[Any],
    *,
    store: Records,
    service: Ingestion,
    chunks: ChunkDeleter,
    queue: TopicRuns,
    user_id: str,
) -> list[Outcome]:
    """Re-ingest each record, then ask for one topic run if anything was indexed."""
    outcomes: list[Outcome] = []
    for record in records:
        outcomes.append(await _reprocess_one(record, store=store, service=service, chunks=chunks))
    if any(outcome.ok for outcome in outcomes):
        await queue.enqueue_topic_run(user_id=user_id, input_id=_run_id("recover"))
    return outcomes


async def _reprocess_one(
    record: Any, *, store: Records, service: Ingestion, chunks: ChunkDeleter
) -> Outcome:
    metadata = IngestMetadata(
        input_id=record.input_id,
        user_id=record.user_id,
        timestamp=datetime.fromisoformat(record.timestamp),
    )
    try:
        if record.audio_key:
            audio = await store.read_object(record.audio_key)
            result = await service.ingest(
                metadata=metadata,
                text=None,
                audio_file=AudioFile(
                    content=audio,
                    filename=record.audio_filename,
                    content_type=record.audio_content_type,
                ),
            )
        elif record.transcript:
            result = await service.ingest(
                metadata=metadata, text=record.transcript, audio_file=None
            )
        else:
            return Outcome(record.input_id, False, "nothing kept to reprocess from")
    except Exception as exc:  # reported per memory; the next one still runs
        return Outcome(record.input_id, False, f"{type(exc).__name__}: {exc}"[:300])

    previous = record.chunks or 0
    stale = [chunk_key(record.input_id, i) for i in range(result.chunks, previous)]
    if stale:
        await chunks.delete_keys(record.user_id, stale)
    return Outcome(record.input_id, True, f"{result.chunks} chunks")


def _run_id(kind: str) -> str:
    # Distinct per call: the queue drops a repeat deduplication id for 5 minutes.
    return f"{kind}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}"


# ------------------------------------------------------------------ the command


class VectorChunks:
    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    async def delete_keys(self, user_id: str, keys: list[str]) -> None:
        await asyncio.to_thread(
            self._client.delete_vectors,
            vectorBucketName=self._bucket,
            indexName=_user_index.index_name(user_id),
            keys=keys,
        )


def deployed_settings(base_session: Any, stack: str, session: Any) -> Any:
    """Settings as the stack's ingest function runs with them, Gradium key resolved."""
    function = f"applepie-{stack}-data-ingestion"
    configuration = base_session.client("lambda").get_function_configuration(FunctionName=function)
    variables = configuration.get("Environment", {}).get("Variables", {})
    settings = _config.Settings(
        _env_file=None, **{name.lower(): value for name, value in variables.items()}
    )
    if settings.gradium_api_key_secret_arn:
        key = _secrets.fetch_secret(
            settings.gradium_api_key_secret_arn,
            region=REGION,
            client=session.client("secretsmanager"),
        )
        settings = settings.model_copy(update={"gradium_api_key": key})
    return settings


def build_service(session: Any, settings: Any, storage: Any) -> Any:
    botocore_config = import_module("botocore.config")
    config = botocore_config.Config(**_import_pdf.RETRY_CONFIG)
    bedrock = session.client("bedrock-runtime", config=config)
    return _ingestion.IngestionService(
        settings,
        transcriber=_transcription.GradiumTranscriber(settings),
        chunker=_semantic_chunking.SemanticChunkerAdapter(
            settings,
            embedding_model=_semantic_chunking.BedrockCohereEmbeddings(
                region=REGION,
                model_id=settings.bedrock_embeddings_model,
                dimension=settings.embedding_dim,
                tokenizer_encoding=settings.semantic_tokenizer_encoding,
                client=bedrock,
            ),
        ),
        embeddings=_embeddings.EmbeddingClient(
            settings,
            embeddings_api=_embeddings.BedrockEmbeddingsAPI(region=REGION, client=bedrock),
        ),
        vector_store=_vector_store.S3VectorStore(
            settings, client=session.client("s3vectors", config=config)
        ),
        audio_storage=storage,
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="recover",
        description="List, reprocess and re-cluster a user's kept memories (operators only).",
    )
    parser.add_argument("--user", required=True, help="the user's Supabase UUID")
    parser.add_argument("--stack", choices=_import_pdf.STACKS, default="dev")
    parser.add_argument(
        "--role-arn", help="override the role (default applepie-<stack>-pdf-import)"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="list the user's memory records")
    action.add_argument(
        "--reprocess", action="store_true", help="re-ingest memories (default: not indexed)"
    )
    action.add_argument("--rebuild-map", action="store_true", help="queue one topic run")
    parser.add_argument("--all", action="store_true", help="with --reprocess: every memory")
    parser.add_argument("--input-id", help="with --reprocess: just this memory")
    args = parser.parse_args(argv)
    if (args.all or args.input_id) and not args.reprocess:
        parser.error("--all and --input-id go with --reprocess")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except ImportRefused as exc:
        print(f"recover: refused: {exc}", file=sys.stderr)
        return 2


async def _run(args: argparse.Namespace) -> int:
    try:
        _user_index.require_uuid(args.user)
    except ValueError as exc:
        raise ImportRefused(f"--user must be a canonical lowercase UUID: {exc}") from exc

    boto3 = import_module("boto3")
    base = boto3.Session(region_name=REGION)
    session, _operator, names = _import_pdf.open_import_session(args.stack, args.role_arn)
    queue = _import_pdf._queue(session, names)

    if args.rebuild_map:
        await queue.enqueue_topic_run(user_id=args.user, input_id=_run_id("rebuild"))
        print("one topic run queued")
        return 0

    settings = deployed_settings(base, args.stack, session)
    storage = _audio_storage.S3AudioStorage(settings, client=session.client("s3"))
    records = sorted(await storage.list_records(args.user), key=lambda r: r.timestamp)

    if args.list:
        for r in records:
            words = len((r.transcript or "").split())
            print(
                f"{r.timestamp}  {r.status:8s}  {r.input_id}  "
                f"{'audio' if r.audio_key else 'text '}  {words:5d} words  {r.error or ''}"
            )
        print(f"{len(records)} memories")
        return 0

    chosen = select(records, everything=args.all, input_id=args.input_id)
    if not chosen:
        print("nothing to reprocess")
        return 0
    service = build_service(session, settings, storage)
    try:
        outcomes = await reprocess(
            chosen,
            store=storage,
            service=service,
            chunks=VectorChunks(session.client("s3vectors"), names.vector_bucket),
            queue=queue,
            user_id=args.user,
        )
    finally:
        await service.aclose()
    for outcome in outcomes:
        print(f"{'ok    ' if outcome.ok else 'FAILED'}  {outcome.input_id}  {outcome.detail}")
    failed = sum(not o.ok for o in outcomes)
    print(f"{len(outcomes) - failed} reprocessed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
