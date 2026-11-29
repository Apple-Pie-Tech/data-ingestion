"""Admin-only PDF import into an existing user's private data (ADR-0011).

    uv run --frozen --group import import-pdf --stack dev --user <uuid> book.pdf
    uv run --frozen --group import import-pdf --stack dev --user <uuid> --list
    uv run --frozen --group import import-pdf --stack dev --user <uuid> --delete <sha256>

Runs the same pipeline as ``POST /ingest`` (IngestionService: semantic
chunking, Cohere embeddings in batches of 96, PutVectors in batches of 500)
with Bedrock, S3 Vectors and SQS reached through the stack's dedicated import
role, ``applepie-<stack>-pdf-import``, with adaptive retries for backoff. The
role is assumed from the operator's own credentials, which must be an IAM
identity: the account root user cannot assume roles. The operator recorded on
every chunk is that caller's ARN, not something typed on the command line.

Needs ``SUPABASE_SECRET_KEY`` (the project's secret or service_role key) to
check the user exists; without it nothing is imported.

Not part of the deployed service: ``pypdf`` lives in the optional ``import``
dependency group, which the Lambda image never installs, and is imported only
when a PDF is read.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

_config = import_module("app.config")
_embeddings = import_module("app.embeddings")
_ingestion = import_module("app.ingestion")
_import_ledger = import_module("app.cli.import_ledger")
_labeling_queue = import_module("app.labeling_queue")
_schemas = import_module("app.schemas")
_semantic_chunking = import_module("app.semantic_chunking")
_supabase_users = import_module("app.cli.supabase_users")
_user_index = import_module("app.user_index")
_vector_store = import_module("app.vector_store")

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

    async def delete_keys(self, user_id: str, keys: list[str]) -> None: ...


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
    _require_user_uuid(user_id)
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


async def delete_import(
    *,
    user_id: str,
    file_sha256: str,
    imports: ImportLedger,
    queue: TopicRuns,
) -> int:
    """Delete one import's chunks from the user's index; returns how many.

    A topic run follows, so the user's map drops the book's topics. Nothing is
    written when the user has no import with that hash.
    """
    _require_user_uuid(user_id)
    keys = await imports.keys_of(user_id, file_sha256)
    if not keys:
        return 0
    await imports.delete_keys(user_id, keys)
    await queue.enqueue_topic_run(user_id=user_id, input_id=f"pdf-delete-{file_sha256[:32]}")
    return len(keys)


def _require_user_uuid(user_id: str) -> None:
    try:
        require_uuid(user_id)
    except ValueError as exc:
        raise ImportRefused(f"--user must be a canonical lowercase UUID: {exc}") from exc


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


# ------------------------------------------------------------------ the command

REGION = "us-east-1"
# One Supabase project serves both stacks (environments/*.tfvars).
SUPABASE_URL = "https://beyeaonteiydmxeaykfq.supabase.co"
STACKS = ("dev", "prod")
# Bedrock throttles a whole book's embedding calls; adaptive mode backs off
# client-side as well as retrying.
RETRY_CONFIG = {"retries": {"mode": "adaptive", "max_attempts": 10}}
ROLE_SESSION_SECONDS = 3600


@dataclass(frozen=True)
class StackNames:
    role_arn: str
    vector_bucket: str
    queue_url: str


def stack_names(stack: str, account: str) -> StackNames:
    base = f"applepie-{stack}"
    return StackNames(
        role_arn=f"arn:aws:iam::{account}:role/{base}-pdf-import",
        vector_bucket=f"{base}-vectors-{account}",
        queue_url=f"https://sqs.{REGION}.amazonaws.com/{account}/{base}-topic-runs.fifo",
    )


def resolve_operator(sts: Any, role_arn: str) -> tuple[str, bool]:
    """The caller's ARN, and whether the import role still has to be assumed."""
    arn = sts.get_caller_identity()["Arn"]
    if arn.endswith(":root"):
        raise ImportRefused(
            "these are the account root user's credentials, and root cannot assume "
            "the import role: sign in as an IAM identity allowed to assume "
            f"{role_arn} (see data-ingestion/README.md, 'Admin PDF import')"
        )
    role_name = role_arn.rsplit("/", 1)[-1]
    already_in_role = f":assumed-role/{role_name}/" in arn
    return arn, not already_in_role


def open_import_session(stack: str, role_arn: str | None) -> tuple[Any, str, StackNames]:
    """A boto3 session in the import role, the operator's ARN and the stack's names."""
    boto3 = import_module("boto3")
    base = boto3.Session(region_name=REGION)
    sts = base.client("sts")
    account = sts.get_caller_identity()["Account"]
    names = stack_names(stack, account)
    if role_arn:
        names = StackNames(role_arn, names.vector_bucket, names.queue_url)
    operator, needs_assume = resolve_operator(sts, names.role_arn)
    if not needs_assume:
        return base, operator, names
    session_name = re.sub(r"[^\w+=,.@-]", "-", operator.rsplit("/", 1)[-1])[:64]
    credentials = sts.assume_role(
        RoleArn=names.role_arn,
        RoleSessionName=session_name or "operator",
        DurationSeconds=ROLE_SESSION_SECONDS,
    )["Credentials"]
    session = boto3.Session(
        aws_access_key_id=credentials["AccessKeyId"],
        aws_secret_access_key=credentials["SecretAccessKey"],
        aws_session_token=credentials["SessionToken"],
        region_name=REGION,
    )
    return session, operator, names


def build_service(session: Any, bucket: str) -> Any:
    """IngestionService as POST /ingest builds it, on the import role's clients."""
    botocore_config = import_module("botocore.config")
    config = botocore_config.Config(**RETRY_CONFIG)
    settings = _config.Settings(_env_file=None, s3_vector_bucket=bucket, aws_region=REGION)
    bedrock = session.client("bedrock-runtime", config=config)
    return _ingestion.IngestionService(
        settings,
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
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="import-pdf",
        description="Import a PDF into an existing user's private data (operators only).",
    )
    parser.add_argument("pdf", nargs="?", type=Path, help="the PDF to import")
    parser.add_argument("--user", required=True, help="the target user's Supabase UUID")
    parser.add_argument("--stack", choices=STACKS, default="dev")
    parser.add_argument(
        "--role-arn", help="override the import role (default applepie-<stack>-pdf-import)"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="list the user's imports")
    action.add_argument("--delete", metavar="SHA256", help="delete one import by file hash")
    args = parser.parse_args(argv)
    if not args.list and not args.delete and args.pdf is None:
        parser.error("give a PDF to import, --list or --delete")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except (ImportRefused, _supabase_users.UserDirectoryError) as exc:
        print(f"import-pdf: refused: {exc}", file=sys.stderr)
        return 2


async def _run(args: argparse.Namespace) -> int:
    _require_user_uuid(args.user)
    if args.delete is not None and not re.fullmatch(r"[0-9a-f]{64}", args.delete):
        raise ImportRefused("--delete takes the file's sha256, 64 lowercase hex digits")
    if args.list or args.delete:
        session, _operator, names = open_import_session(args.stack, args.role_arn)
        imports = _import_ledger.S3VectorImports(session.client("s3vectors"), names.vector_bucket)
        if args.list:
            for item in await imports.list(args.user):
                print(f"{item.file_sha256}  {item.chunks:5d} chunks  {item.operator}")
            return 0
        deleted = await delete_import(
            user_id=args.user,
            file_sha256=args.delete,
            imports=imports,
            queue=_queue(session, names),
        )
        print(f"deleted {deleted} chunks of {args.delete}")
        return 0

    # Checked before any AWS call. import_pdf then checks the user exists, and
    # refuses, before the first write.
    directory = _supabase_users.SupabaseUserDirectory(
        os.environ.get("SUPABASE_URL", SUPABASE_URL), os.environ.get("SUPABASE_SECRET_KEY")
    )
    if not args.pdf.is_file():
        raise ImportRefused(f"{args.pdf} is not a file")

    session, operator, names = open_import_session(args.stack, args.role_arn)
    service = build_service(session, names.vector_bucket)
    try:
        report = await import_pdf(
            user_id=args.user,
            pdf_path=args.pdf,
            operator=operator,
            now=datetime.now(UTC),
            directory=directory,
            service=service,
            queue=_queue(session, names),
            imports=_import_ledger.S3VectorImports(
                session.client("s3vectors"), names.vector_bucket
            ),
        )
    finally:
        await service.aclose()
    print(
        f"imported {report.chunks} chunks of {args.pdf.name} (sha256 {report.file_sha256}) "
        f"for {report.user_id} as {report.input_id}; one topic run queued"
    )
    return 0


def _queue(session: Any, names: StackNames) -> Any:
    return _labeling_queue.SqsTopicRunQueue(
        names.queue_url, region=REGION, client=session.client("sqs")
    )


if __name__ == "__main__":
    raise SystemExit(main())
