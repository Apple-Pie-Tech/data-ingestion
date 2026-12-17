"""Operator tool: delete everything one user has in one stack (testers' deletion requests).

    uv run --frozen delete-user --stack dev --user <uuid>                    # dry run: counts only
    uv run --frozen delete-user --stack dev --user <uuid> --yes              # delete
    uv run --frozen delete-user --stack prod --allow-prod --user <uuid> --yes
    uv run --frozen delete-user --stack dev --user <uuid> --yes --delete-account

Without ``--yes`` nothing is deleted: each store is listed with what it holds.
The stack has no default, and prod is refused unless ``--allow-prod`` is given
as well. Running it again after a complete delete finds nothing and changes
nothing.

What it deletes, in the stack's resources (names as infrastructure/aws builds them):

- the user's S3 Vectors index, ``user-<sha256(user_id)[:32]>``: every chunk,
  topic centre and PDF import of theirs (the index is theirs alone, ADR-0003);
- every version and delete marker under ``audio/<user_id>/`` in the audio
  bucket: recordings and their record.json (app/memory_records.py). The
  bucket is versioned, so a plain delete would only hide them for 30 days;
- their podcast rows in the podcasts table and each podcast's files
  (``<podcast_id>/...``) in the podcasts bucket (data-provision-api);
- their quota counters and tier in the usage table (app/usage_quota.py);
- with ``--delete-account``, their Supabase Auth user (email, name). One
  Supabase project serves both stacks, so this is opt-in: run it once, after
  the stacks' data is gone. Needs ``SUPABASE_SECRET_KEY``.

Every ``--yes`` run appends one JSON line to
``$XDG_STATE_HOME/applepie/delete-user.jsonl`` (``~/.local/state/...`` when
unset): who ran it (the STS caller ARN), the stack, the user id, when, and each
store's result. Dry runs write nothing.

All of it runs with the operator's own AWS credentials. Neither the ingest role
nor the import role can delete audio (infrastructure commit "version the audio
bucket and drop ingest's delete permission"), and no service role can delete an
index or a podcast row.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

_stacks = import_module("app.cli.stacks")
_supabase_users = import_module("app.cli.supabase_users")
_user_index = import_module("app.user_index")

REGION = _stacks.REGION
STACKS = _stacks.STACKS
SUPABASE_URL = _stacks.SUPABASE_URL
MAX_KEYS_PER_DELETE_OBJECTS = 1000
LIST_VECTORS_PAGE = 1000

LEFT_IN_PLACE = """\
Not deleted by this command:
  - the Supabase account (email, name), unless --delete-account; it serves both stacks
  - the other stack: run this again with the other --stack
  - topic-run queue messages ({user_id, input_id} only): expire within 4 days, DLQ 14 days
  - CloudWatch logs that mention the user id: expire after the log retention (7 days)
  - RevenueCat customer record, if they used the native app: delete it in RevenueCat
  - copies on the tester's phone or browser (app storage)"""


class DeletionError(RuntimeError):
    """A store could not be fully deleted; a re-run continues where it stopped."""


class Refused(RuntimeError):
    """The command was refused before anything was read or deleted."""


@dataclass(frozen=True)
class Found:
    count: int
    detail: str = ""
    items: tuple[str, ...] = ()


class Store(Protocol):
    label: str

    def find(self, user_id: str) -> Found: ...

    def delete(self, user_id: str) -> int: ...


@dataclass(frozen=True)
class StoreResult:
    label: str
    found: Found | None
    deleted: int | None
    error: str | None = None
    skipped: str | None = None


# ------------------------------------------------------------------ the stores


class VectorIndex:
    """The user's own S3 Vectors index, deleted whole (DeleteIndex)."""

    label = "vector index"

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def find(self, user_id: str) -> Found:
        index = _user_index.index_name(user_id)
        count = 0
        token: str | None = None
        try:
            while True:
                request: dict[str, Any] = {
                    "vectorBucketName": self._bucket,
                    "indexName": index,
                    "maxResults": LIST_VECTORS_PAGE,
                    "returnData": False,
                    "returnMetadata": False,
                }
                if token:
                    request["nextToken"] = token
                page = self._client.list_vectors(**request)
                count += len(page.get("vectors", []))
                token = page.get("nextToken")
                if not token:
                    break
        except Exception as exc:
            if _error_code(exc) == "NotFoundException":
                return Found(0, f"{index} (none)")
            raise
        return Found(count, f"vectors in {index}")

    def delete(self, user_id: str) -> int:
        count = self.find(user_id).count
        try:
            self._client.delete_index(
                vectorBucketName=self._bucket, indexName=_user_index.index_name(user_id)
            )
        except Exception as exc:
            if _error_code(exc) == "NotFoundException":
                return 0
            raise
        return count


class AudioObjects:
    """Recordings and memory records under ``audio/<user_id>/``, every version."""

    label = "audio + memory records"

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def find(self, user_id: str) -> Found:
        prefix = _audio_prefix(user_id)
        versions = list(_versions(self._client, self._bucket, prefix))
        memories = sorted({key[len(prefix) :].split("/", 1)[0] for key, _ in versions})
        return Found(len(versions), f"object versions in {len(memories)} memories", tuple(memories))

    def delete(self, user_id: str) -> int:
        return _delete_prefix(self._client, self._bucket, _audio_prefix(user_id))


class Podcasts:
    """The user's podcast rows (DynamoDB) and each podcast's files (S3)."""

    label = "podcasts"

    def __init__(self, table: Any, s3_client: Any, bucket: str) -> None:
        self._table = table
        self._s3 = s3_client
        self._bucket = bucket

    def find(self, user_id: str) -> Found:
        rows = self._rows(user_id)
        files = sum(
            len(list(_versions(self._s3, self._bucket, _podcast_prefix(row["id"])))) for row in rows
        )
        items = tuple(f"{row['id']}  {row.get('label', '')}" for row in rows)
        return Found(len(rows), f"podcasts, {files} files", items)

    def delete(self, user_id: str) -> int:
        deleted = 0
        for row in self._rows(user_id):
            # Files first: if this stops halfway, the row is still there to find.
            _delete_prefix(self._s3, self._bucket, _podcast_prefix(row["id"]))
            try:
                self._table.delete_item(
                    Key={"id": row["id"]},
                    ConditionExpression="user_id = :u",
                    ExpressionAttributeValues={":u": user_id},
                )
            except Exception as exc:
                if _error_code(exc) == "ConditionalCheckFailedException":
                    continue  # already gone
                raise
            deleted += 1
        return deleted

    def _rows(self, user_id: str) -> list[dict[str, Any]]:
        _user_index.require_uuid(user_id)
        rows: list[dict[str, Any]] = []
        start: dict[str, Any] | None = None
        while True:
            request: dict[str, Any] = {
                "FilterExpression": "user_id = :u",
                "ExpressionAttributeValues": {":u": user_id},
                "ProjectionExpression": "#id, user_id, #label",
                "ExpressionAttributeNames": {"#id": "id", "#label": "label"},
            }
            if start:
                request["ExclusiveStartKey"] = start
            page = self._table.scan(**request)
            rows.extend(item for item in page.get("Items", []) if item["user_id"] == user_id)
            start = page.get("LastEvaluatedKey")
            if not start:
                return rows


class UsageRecords:
    """The user's quota counters and tier (ADR-0014). Deleting them resets both."""

    label = "usage records"

    def __init__(self, table: Any) -> None:
        self._table = table

    def find(self, user_id: str) -> Found:
        records = self._records(user_id)
        return Found(len(records), "quota counters and tier")

    def delete(self, user_id: str) -> int:
        records = self._records(user_id)
        for record in records:
            self._table.delete_item(Key={"user_id": user_id, "record": record})
        return len(records)

    def _records(self, user_id: str) -> list[str]:
        _user_index.require_uuid(user_id)
        records: list[str] = []
        start: dict[str, Any] | None = None
        while True:
            request: dict[str, Any] = {
                "KeyConditionExpression": "user_id = :u",
                "ExpressionAttributeValues": {":u": user_id},
                "ProjectionExpression": "#record",
                "ExpressionAttributeNames": {"#record": "record"},
            }
            if start:
                request["ExclusiveStartKey"] = start
            page = self._table.query(**request)
            records.extend(item["record"] for item in page.get("Items", []))
            start = page.get("LastEvaluatedKey")
            if not start:
                return records


class SupabaseAccount:
    """The Supabase Auth user (email and name from Google). Shared by both stacks."""

    label = "supabase account"
    # Deleted only once every store before it succeeded: without the account,
    # nobody can sign in to see, or ask again about, the data still left.
    only_after_others = True

    def __init__(self, directory: Any) -> None:
        self._directory = directory

    def find(self, user_id: str) -> Found:
        return Found(1 if self._directory.exists(user_id) else 0, "account")

    def delete(self, user_id: str) -> int:
        return 1 if self._directory.delete(user_id) else 0


# ------------------------------------------------------------------ S3 helpers


def _audio_prefix(user_id: str) -> str:
    # A canonical UUID only: an empty or partial id would widen the prefix to
    # other users' recordings.
    return f"audio/{_user_index.require_uuid(user_id)}/"


def _podcast_prefix(podcast_id: Any) -> str:
    try:
        canonical = str(uuid.UUID(str(podcast_id)))
    except ValueError:
        canonical = None
    if canonical != podcast_id:
        raise DeletionError(f"podcast row has a malformed id {podcast_id!r}; not deleting by it")
    return f"{podcast_id}/"


def _versions(client: Any, bucket: str, prefix: str) -> Iterator[tuple[str, str]]:
    """Every (key, version id) under the prefix, delete markers included."""
    markers: dict[str, str] = {}
    while True:
        page = client.list_object_versions(Bucket=bucket, Prefix=prefix, **markers)
        for entry in (page.get("Versions") or []) + (page.get("DeleteMarkers") or []):
            yield entry["Key"], entry["VersionId"]
        if not page.get("IsTruncated"):
            return
        markers = {
            "KeyMarker": page["NextKeyMarker"],
            "VersionIdMarker": page["NextVersionIdMarker"],
        }


def _delete_prefix(client: Any, bucket: str, prefix: str) -> int:
    """Permanently delete every version under the prefix; returns how many."""
    entries = list(_versions(client, bucket, prefix))
    for start in range(0, len(entries), MAX_KEYS_PER_DELETE_OBJECTS):
        batch = entries[start : start + MAX_KEYS_PER_DELETE_OBJECTS]
        response = client.delete_objects(
            Bucket=bucket,
            Delete={
                "Objects": [{"Key": key, "VersionId": version} for key, version in batch],
                "Quiet": True,
            },
        )
        errors = response.get("Errors") or []
        if errors:
            first = errors[0]
            raise DeletionError(
                f"s3://{bucket}: {len(errors)} versions not deleted "
                f"({first.get('Code')} on {first.get('Key')})"
            )
    return len(entries)


def _error_code(exc: BaseException) -> str | None:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    error = response.get("Error")
    return error.get("Code") if isinstance(error, dict) else None


# ------------------------------------------------------------------ the run


def run(user_id: str, stores: Sequence[Store], *, confirm: bool) -> list[StoreResult]:
    """Survey each store and, when confirmed, delete what it holds.

    One store failing does not stop the others; the summary reports it and a
    re-run picks up what is left. A store marked ``only_after_others`` (the
    Supabase account) is surveyed but not deleted when an earlier store failed.
    """
    results: list[StoreResult] = []
    for store in stores:
        found: Found | None = None
        try:
            found = store.find(user_id)
            failed = [r.label for r in results if r.error]
            if confirm and failed and getattr(store, "only_after_others", False):
                skipped = f"not deleted because {', '.join(failed)} failed"
                results.append(StoreResult(store.label, found, None, skipped=skipped))
                continue
            deleted = None
            if confirm:
                deleted = store.delete(user_id) if found.count else 0
            results.append(StoreResult(store.label, found, deleted))
        except Exception as exc:  # reported per store
            results.append(
                StoreResult(store.label, found, None, f"{type(exc).__name__}: {exc}"[:300])
            )
    return results


def summary(results: list[StoreResult], *, stack: str, user_id: str, confirm: bool) -> str:
    lines = [f"delete-user: stack {stack}, user {user_id}"]
    if not confirm:
        lines.append("DRY RUN: nothing was deleted. Re-run with --yes to delete.")
    for result in results:
        found = result.found
        held = f"{found.count:5d} {found.detail}" if found else "    ? (not read)"
        if result.error:
            outcome = f"FAILED  {result.error}"
        elif result.skipped:
            outcome = f"SKIPPED {result.skipped}"
        elif result.deleted is None:
            outcome = "would delete" if found and found.count else "nothing"
        else:
            outcome = f"deleted {result.deleted}"
        lines.append(f"  {result.label:24s} {held:52s} {outcome}")
        for item in found.items if found else ():
            lines.append(f"      {item}")
    failed = [r.label for r in results if r.error]
    if failed:
        lines.append(f"{len(failed)} store(s) FAILED: {', '.join(failed)}. Re-run to finish.")
    elif confirm:
        lines.append("Done. A re-run should find nothing.")
    lines.append(LEFT_IN_PLACE)
    return "\n".join(lines)


# ------------------------------------------------------------------ the audit record


def audit_log_path() -> Path:
    """Where confirmed runs are recorded: the operator's XDG state directory."""
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_home) / "applepie" / "delete-user.jsonl"


def audit_record(
    results: list[StoreResult], *, operator: str, stack: str, user_id: str
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "operator": operator,
        "stack": stack,
        "user_id": user_id,
        "stores": [
            {
                "store": result.label,
                "found": result.found.count if result.found else None,
                "deleted": result.deleted,
                "error": result.error,
                "skipped": result.skipped,
            }
            for result in results
        ],
    }


def append_audit_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")


# ------------------------------------------------------------------ the command


@dataclass(frozen=True)
class ResourceNames:
    vector_bucket: str
    audio_bucket: str
    podcast_bucket: str
    podcast_table: str
    usage_table: str


def resource_names(stack: str, account: str) -> ResourceNames:
    """As infrastructure/aws names them (vectors.tf, storage.tf)."""
    base = f"applepie-{stack}"
    return ResourceNames(
        vector_bucket=f"{base}-vectors-{account}",
        audio_bucket=f"{base}-audio-{account}",
        podcast_bucket=f"{base}-podcasts-{account}",
        podcast_table=f"{base}-podcasts",
        usage_table=f"{base}-usage",
    )


def build_stores(args: argparse.Namespace) -> tuple[str, list[Store]]:
    """The stores, on the operator's own credentials; returns the operator's ARN too."""
    boto3 = import_module("boto3")
    session = boto3.Session(region_name=REGION)
    identity = session.client("sts").get_caller_identity()
    names = resource_names(args.stack, identity["Account"])
    s3 = session.client("s3")
    dynamodb = session.resource("dynamodb")
    stores: list[Store] = [
        VectorIndex(session.client("s3vectors"), names.vector_bucket),
        AudioObjects(s3, names.audio_bucket),
        Podcasts(dynamodb.Table(names.podcast_table), s3, names.podcast_bucket),
        UsageRecords(dynamodb.Table(names.usage_table)),
    ]
    if args.delete_account:
        directory = _supabase_users.SupabaseUserDirectory(
            os.environ.get("SUPABASE_URL", SUPABASE_URL), os.environ.get("SUPABASE_SECRET_KEY")
        )
        stores.append(SupabaseAccount(directory))
    return identity["Arn"], stores


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="delete-user",
        description="Delete one user's data from one stack (operators only). Dry run by default.",
    )
    parser.add_argument("--user", required=True, help="the user's Supabase UUID")
    parser.add_argument("--stack", required=True, choices=STACKS, help="no default, on purpose")
    parser.add_argument("--allow-prod", action="store_true", help="required with --stack prod")
    parser.add_argument("--yes", action="store_true", help="delete; without it, a dry run")
    parser.add_argument(
        "--delete-account",
        action="store_true",
        help="also delete the Supabase account (both stacks; needs SUPABASE_SECRET_KEY)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.stack == "prod" and not args.allow_prod:
            raise Refused("--stack prod deletes real users' data: add --allow-prod to mean it")
        try:
            _user_index.require_uuid(args.user)
        except ValueError as exc:
            raise Refused(f"--user must be a canonical lowercase UUID: {exc}") from exc
        operator, stores = build_stores(args)
    except (Refused, _supabase_users.UserDirectoryError) as exc:
        print(f"delete-user: refused: {exc}", file=sys.stderr)
        return 2
    print(f"operator: {operator}")
    results = run(args.user, stores, confirm=args.yes)
    print(summary(results, stack=args.stack, user_id=args.user, confirm=args.yes))
    exit_code = 1 if any(r.error for r in results) else 0
    if args.yes:
        path = audit_log_path()
        record = audit_record(results, operator=operator, stack=args.stack, user_id=args.user)
        try:
            append_audit_record(path, record)
        except OSError as exc:
            print(
                f"delete-user: could not write the audit record to {path}: {exc}", file=sys.stderr
            )
            print(f"delete-user: record it by hand: {json.dumps(record)}", file=sys.stderr)
            return 1
        print(f"audit: recorded in {path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
