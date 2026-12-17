import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator
from functools import lru_cache
from importlib import import_module
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

_config = import_module("app.config")
_audio_storage = import_module("app.audio_storage")
_embeddings = import_module("app.embeddings")
_ingestion = import_module("app.ingestion")
_schemas = import_module("app.schemas")
_labeling_queue = import_module("app.labeling_queue")
_transcription = import_module("app.transcription")
_vector_store = import_module("app.vector_store")
_supabase_jwt = import_module("app.supabase_jwt")
_user_index = import_module("app.user_index")
_usage_quota = import_module("app.usage_quota")

Settings = _config.Settings
get_settings = _config.get_settings
AudioStorageError = _audio_storage.AudioStorageError
EmbeddingError = _embeddings.EmbeddingError
AudioFile = _ingestion.AudioFile
IngestionService = _ingestion.IngestionService
IngestionValidationError = _ingestion.IngestionValidationError
IngestMetadata = _schemas.IngestMetadata
IngestRequest = _schemas.IngestRequest
IngestResult = _schemas.IngestResult
TopicRunQueue = _labeling_queue.TopicRunQueue
SqsTopicRunQueue = _labeling_queue.SqsTopicRunQueue
TranscriptionError = _transcription.TranscriptionError
AudioTooLongError = _transcription.AudioTooLongError
VectorStoreError = _vector_store.VectorStoreError
SupabaseIdentity = _supabase_jwt.SupabaseIdentity
SupabaseJwtError = _supabase_jwt.SupabaseJwtError
SupabaseJwtUnavailableError = _supabase_jwt.SupabaseJwtUnavailableError
SupabaseJwtVerifier = _supabase_jwt.SupabaseJwtVerifier
require_uuid = _user_index.require_uuid
measure_audio_seconds = _transcription.measure_audio_seconds
QuotaExceededError = _usage_quota.QuotaExceededError
QuotaUnavailableError = _usage_quota.QuotaUnavailableError
UsageQuota = _usage_quota.UsageQuota
parse_tiers = _usage_quota.parse_tiers

logger = logging.getLogger(__name__)


def _configured_ingest_api_key(settings: Settings) -> str:
    return (settings.ingest_api_key or "").strip()


def _configured_supabase_url(settings: Settings) -> str:
    return (settings.supabase_url or "").strip()


def _parse_cors_allow_origins(raw_value: str) -> list[str]:
    return [origin for origin in (item.strip() for item in raw_value.split(",")) if origin]


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    application = FastAPI(title="Apple Pie Data Ingestion", version="0.1.0")

    cors_allow_origins = _parse_cors_allow_origins(resolved_settings.cors_allow_origins)
    if cors_allow_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_credentials=False,
            allow_headers=["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_origins=cors_allow_origins,
        )

    if not _configured_ingest_api_key(resolved_settings):
        logger.warning(
            "INGEST_API_KEY is not set; /ingest accepts unauthenticated requests"
        )

    if not resolved_settings.usage_table:
        logger.warning("USAGE_TABLE is not set; /ingest applies no per-user quota")

    if not _configured_supabase_url(resolved_settings):
        # With SUPABASE_URL unset the x-api-key above would be the only gate,
        # and that key is public by construction -- the UI ships it in its
        # JavaScript bundle. So /ingest refuses with 503 unless the local-only
        # flag says otherwise (get_supabase_identity).
        if resolved_settings.allow_unauthenticated_local:
            logger.warning(
                "SUPABASE_URL is not set and ALLOW_UNAUTHENTICATED_LOCAL is true; "
                "/ingest accepts requests with no verified user (local only)"
            )
        else:
            logger.error(
                "SUPABASE_URL is not set; /ingest refuses every request with 503"
            )

    return application


app = create_app()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def require_ingest_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Verify the ``x-api-key`` header against ``INGEST_API_KEY``.

    When ``INGEST_API_KEY`` is unset or blank the check is **skipped**, not
    failed. Failing closed would leave a fresh clone with no ``.env`` unable to
    ingest anything, and local development is the path this service has to keep
    working; ``create_app`` logs a warning so an unprotected deployment is not
    silent. Set ``INGEST_API_KEY`` to turn the check on.

    The 401 carries no detail about the expected key.
    """
    expected = _configured_ingest_api_key(settings)
    if not expected:
        return

    provided = x_api_key or ""
    if not secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="unauthorized")


@lru_cache(maxsize=1)
def _build_supabase_verifier(
    supabase_url: str,
    audience: str,
    hs256_secret: str | None,
    cache_seconds: int,
) -> SupabaseJwtVerifier:
    """One verifier per process, so its key cache survives between requests.

    Cached on the values rather than on Settings because Settings is not
    hashable. Under the Lambda Web Adapter the uvicorn process outlives a single
    invocation, so this is also the cross-invocation cache -- see
    app/supabase_jwt.py.
    """
    return SupabaseJwtVerifier(
        supabase_url=supabase_url,
        audience=audience,
        hs256_secret=hs256_secret,
        cache_seconds=cache_seconds,
    )


def get_supabase_verifier(
    settings: Annotated[Settings, Depends(get_settings)],
) -> SupabaseJwtVerifier | None:
    """None when SUPABASE_URL is unset; get_supabase_identity then refuses."""
    supabase_url = _configured_supabase_url(settings)
    if not supabase_url:
        return None

    return _build_supabase_verifier(
        supabase_url,
        settings.supabase_jwt_audience,
        (settings.supabase_jwt_secret or "").strip() or None,
        settings.supabase_jwks_cache_seconds,
    )


async def get_supabase_identity(
    settings: Annotated[Settings, Depends(get_settings)],
    verifier: Annotated[SupabaseJwtVerifier | None, Depends(get_supabase_verifier)],
    authorization: Annotated[str | None, Header()] = None,
) -> SupabaseIdentity | None:
    """Verify the `Authorization: Bearer <supabase access token>` header.

    With ``SUPABASE_URL`` unset this fails closed with 503
    ``auth_not_configured``: the body's user_id would otherwise be taken on
    trust. Only ``ALLOW_UNAUTHENTICATED_LOCAL=true`` -- local development,
    never set by Terraform -- turns that into a skip and returns None.

    Once it *is* set there is no path back to unauthenticated: a missing header,
    a non-Bearer scheme, a bad signature, an expired token, the wrong issuer or
    audience all raise 401. A JWKS endpoint that cannot be reached raises 503
    instead -- answering 401 would blame the user for a Supabase outage, and
    answering 200 would turn a network blip into an authentication bypass.

    The 401 body is identical to the one ``require_ingest_api_key`` returns, so
    the response does not reveal which of the two gates refused.
    """
    if verifier is None:
        if settings.allow_unauthenticated_local:
            return None
        raise HTTPException(status_code=503, detail="auth_not_configured")

    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return await verifier.verify(token.strip())
    except SupabaseJwtUnavailableError as exc:
        logger.exception("could not verify the access token: Supabase is unreachable")
        raise HTTPException(status_code=503, detail="auth_unavailable") from exc
    except SupabaseJwtError as exc:
        # Logged without the token, at warning: a rejected token is routine.
        logger.warning("rejected an access token: %s", exc)
        raise HTTPException(
            status_code=401,
            detail="unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def get_ingestion_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[IngestionService]:
    service = IngestionService(settings)
    try:
        yield service
    finally:
        await service.aclose()


def get_topic_run_queue(
    settings: Annotated[Settings, Depends(get_settings)],
) -> TopicRunQueue | None:
    # Unset locally, where there is no queue: the ingest still succeeds and no
    # topic run is asked for. Terraform always sets it.
    if not settings.topic_run_queue_url:
        return None
    return _cached_topic_run_queue(settings.topic_run_queue_url, settings.aws_region)


@lru_cache(maxsize=4)
def _cached_topic_run_queue(queue_url: str, region: str) -> TopicRunQueue:
    # One boto3 client per execution environment, not one per request.
    return SqsTopicRunQueue(queue_url, region=region)


def get_usage_quota(
    settings: Annotated[Settings, Depends(get_settings)],
) -> UsageQuota | None:
    """None when USAGE_TABLE is unset (local runs): nothing is metered."""
    if not settings.usage_table:
        return None
    return _cached_usage_quota(settings.usage_table, settings.usage_tiers, settings.aws_region)


@lru_cache(maxsize=1)
def _cached_usage_quota(table: str, tiers: str, region: str) -> UsageQuota:
    client = import_module("boto3").client("dynamodb", region_name=region)
    return UsageQuota(table=table, tiers=parse_tiers(tiers), client=client)


async def parse_ingest_request(
    metadata: Annotated[str, Form()],
    settings: Annotated[Settings, Depends(get_settings)],
    text: Annotated[str | None, Form()] = None,
    audio: Annotated[UploadFile | None, File()] = None,
) -> IngestRequest:
    try:
        metadata_model = IngestMetadata.model_validate_json(metadata)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="metadata must be valid JSON") from exc

    normalized_text = text.strip() if text else ""
    if normalized_text:
        if len(normalized_text) > settings.max_text_chars:
            raise HTTPException(status_code=400, detail="text exceeds maximum length")
        return IngestRequest(
            metadata=metadata_model,
            text=normalized_text,
            source="text",
        )

    audio_bytes: bytes | None = None
    audio_filename: str | None = None
    audio_content_type: str | None = None

    if audio is not None:
        audio_bytes = await audio.read()
        if len(audio_bytes) > settings.max_audio_bytes:
            raise HTTPException(status_code=400, detail="audio exceeds maximum size")
        audio_filename = audio.filename
        audio_content_type = audio.content_type

    if not normalized_text and not audio_bytes:
        raise HTTPException(status_code=400, detail="text or audio required")

    return IngestRequest(
        metadata=metadata_model,
        audio_bytes=audio_bytes,
        audio_filename=audio_filename,
        audio_content_type=audio_content_type,
        source="audio",
    )


@app.post(
    "/ingest",
    response_model=IngestResult,
    response_model_exclude_none=True,
    # Both gates listed here rather than only as handler parameters, so they run
    # before the request body is parsed -- an unauthenticated caller gets a 401
    # without this service reading, buffering or transcoding their upload.
    dependencies=[Depends(require_ingest_api_key), Depends(get_supabase_identity)],
)
async def ingest(
    request: Annotated[IngestRequest, Depends(parse_ingest_request)],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    topic_run_queue: Annotated[TopicRunQueue | None, Depends(get_topic_run_queue)],
    settings: Annotated[Settings, Depends(get_settings)],
    quota: Annotated[UsageQuota | None, Depends(get_usage_quota)],
    # Declared again as a parameter to read the claims. FastAPI caches a
    # dependency by callable within a request, so it still runs exactly once.
    identity: Annotated[SupabaseIdentity | None, Depends(get_supabase_identity)] = None,
) -> IngestResult:
    # The body carries user_id, so without this check any authenticated caller
    # could file memories under someone else's id -- and before this change any
    # caller at all could, since the only gate was a key published in the UI
    # bundle. The token's `sub` is the one identity assertion a caller cannot
    # forge, so it wins over the body.
    if identity is not None and request.metadata.user_id != identity.user_id:
        raise HTTPException(status_code=403, detail="user_id does not match the token")

    # The user id names the user's own vector index (app/user_index.py), so it
    # must be the canonical UUID Supabase issues as `sub`: any other spelling
    # would land the memory in a different index.
    try:
        require_uuid(request.metadata.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="user_id must be a UUID") from exc

    # Before anything is stored or sent to a paid API.
    await _charge_quota(quota, request, settings)

    try:
        result = await service.ingest(
            metadata=request.metadata,
            text=request.text,
            audio_file=_build_audio_file(request),
        )
    except HTTPException:
        raise
    except IngestionValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Each handler below collapses a real failure into an opaque detail string.
    # Log the traceback first: without it a broken dependency shows up as a bare
    # 503 in the client and nothing at all in the service log, which is how the
    # audio-storage breakage (ISSUES.md E54) stayed hidden.
    except AudioStorageError as exc:
        logger.exception("ingest failed: audio storage unavailable")
        raise HTTPException(status_code=503, detail="audio_storage_unavailable") from exc
    except TranscriptionError as exc:
        logger.exception("ingest failed: transcription unavailable")
        raise HTTPException(status_code=502, detail="transcription_unavailable") from exc
    except EmbeddingError as exc:
        logger.exception("ingest failed: embeddings unavailable")
        raise HTTPException(status_code=502, detail="embedding_unavailable") from exc
    except VectorStoreError as exc:
        logger.exception("ingest failed: vector store unavailable")
        raise HTTPException(status_code=503, detail="vector_store_unavailable") from exc
    except Exception as exc:
        logger.exception("ingest failed with an unhandled error")
        raise HTTPException(status_code=500, detail="internal_server_error") from exc

    await _enqueue_topic_run(topic_run_queue, request.metadata)
    return result


async def _charge_quota(
    quota: UsageQuota | None, request: IngestRequest, settings: Settings
) -> None:
    """Refuse an over-long recording, then count this attempt (ADR-0014)."""
    amounts = {"memories": 1}
    if request.audio_bytes is not None:
        try:
            amounts["audio_seconds"] = await asyncio.to_thread(
                measure_audio_seconds,
                request.audio_bytes,
                filename=request.audio_filename,
                content_type=request.audio_content_type,
                max_seconds=settings.max_audio_seconds,
            )
        except AudioTooLongError as exc:
            raise HTTPException(status_code=400, detail="audio exceeds maximum size") from exc
    if quota is None:
        return

    user_id = request.metadata.user_id
    try:
        await asyncio.to_thread(quota.consume, user_id, amounts)
    except QuotaExceededError as exc:
        logger.warning("refused /ingest for user %s: %s", user_id, exc.code)
        raise HTTPException(status_code=429, detail=exc.code) from exc
    except QuotaUnavailableError as exc:
        logger.exception("could not check the usage quota")
        raise HTTPException(status_code=503, detail="quota_unavailable") from exc


def _build_audio_file(request: IngestRequest) -> AudioFile | None:
    if request.audio_bytes is None:
        return None

    return AudioFile(
        content=request.audio_bytes,
        filename=request.audio_filename,
        content_type=request.audio_content_type,
    )


async def _enqueue_topic_run(queue: TopicRunQueue | None, metadata: IngestMetadata) -> None:
    """Ask for this user's topic run (ADR-0006), synchronously, or fail the request.

    Sent before the response rather than as a background task, which Lambda
    may freeze once the response is out. The queue retries a failed send; if
    it still fails, the request answers 503 so the client retries the whole
    ingest. That retry is idempotent: the same input_id gives the same chunk
    keys (overwritten), the same audio object key and the same deduplication
    id. Without the 503 the recording would stay off the user's map until
    their next run.
    """
    if queue is None:
        return
    try:
        await queue.enqueue_topic_run(user_id=metadata.user_id, input_id=metadata.input_id)
    except Exception as exc:
        logger.exception("topic_run_enqueue_failed input_id=%s", metadata.input_id)
        raise HTTPException(status_code=503, detail="topic_run_enqueue_failed") from exc
