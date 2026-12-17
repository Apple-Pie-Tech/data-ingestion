from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from app.cli import delete_user
from app.user_index import index_name

USER = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
OTHER = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
POD_1 = "11111111-1111-4111-8111-111111111111"
POD_2 = "22222222-2222-4222-8222-222222222222"


@pytest.fixture(autouse=True)
def _audit_log_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Confirmed runs append an audit record; never to the developer's real state dir."""
    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    return state / "applepie" / "delete-user.jsonl"


class AwsError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


# ------------------------------------------------------------------ fakes


class FakeVectors:
    """S3 Vectors: indexes by name, each a list of keys; pages of two."""

    def __init__(self, indexes: dict[str, list[str]]) -> None:
        self.indexes = {name: list(keys) for name, keys in indexes.items()}
        self.deleted: list[str] = []

    def list_vectors(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["returnData"] is False
        keys = self._index(kwargs["indexName"])
        start = int(kwargs.get("nextToken") or 0)
        page = {"vectors": [{"key": key} for key in keys[start : start + 2]]}
        if start + 2 < len(keys):
            page["nextToken"] = str(start + 2)
        return page

    def delete_index(self, **kwargs: Any) -> dict[str, Any]:
        self._index(kwargs["indexName"])
        del self.indexes[kwargs["indexName"]]
        self.deleted.append(kwargs["indexName"])
        return {}

    def _index(self, name: str) -> list[str]:
        if name not in self.indexes:
            raise AwsError("NotFoundException")
        return self.indexes[name]


class FakeS3:
    """A versioned bucket: (key, version id) pairs plus delete markers; pages of two."""

    def __init__(self, versions: list[tuple[str, str]], markers: list[tuple[str, str]]) -> None:
        self.versions = list(versions)
        self.markers = list(markers)
        self.delete_calls: list[list[dict[str, str]]] = []
        self.fail_keys: set[str] = set()

    def list_object_versions(self, **kwargs: Any) -> dict[str, Any]:
        prefix = kwargs["Prefix"]
        everything = [("v", k, v) for k, v in self.versions] + [
            ("m", k, v) for k, v in self.markers
        ]
        matching = [item for item in everything if item[1].startswith(prefix)]
        start = int(kwargs.get("KeyMarker") or 0)
        page_items = matching[start : start + 2]
        page: dict[str, Any] = {
            "Versions": [{"Key": k, "VersionId": v} for kind, k, v in page_items if kind == "v"],
            "DeleteMarkers": [
                {"Key": k, "VersionId": v} for kind, k, v in page_items if kind == "m"
            ],
            "IsTruncated": start + 2 < len(matching),
        }
        if page["IsTruncated"]:
            page["NextKeyMarker"] = str(start + 2)
            page["NextVersionIdMarker"] = "x"
        return page

    def delete_objects(self, **kwargs: Any) -> dict[str, Any]:
        objects = kwargs["Delete"]["Objects"]
        assert len(objects) <= 1000
        self.delete_calls.append(objects)
        errors = []
        for item in objects:
            pair = (item["Key"], item["VersionId"])
            if item["Key"] in self.fail_keys:
                errors.append({"Key": item["Key"], "Code": "AccessDenied"})
                continue
            if pair in self.versions:
                self.versions.remove(pair)
            if pair in self.markers:
                self.markers.remove(pair)
        return {"Errors": errors} if errors else {}


class FakeTable:
    """The podcasts table: rows by id; scans in pages of one."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = {row["id"]: dict(row) for row in rows}

    def scan(self, **kwargs: Any) -> dict[str, Any]:
        wanted = kwargs["ExpressionAttributeValues"][":u"]
        matching = [row for row in self.rows.values() if row["user_id"] == wanted]
        start = int((kwargs.get("ExclusiveStartKey") or {}).get("n", 0))
        page: dict[str, Any] = {"Items": matching[start : start + 1]}
        if start + 1 < len(matching):
            page["LastEvaluatedKey"] = {"n": start + 1}
        return page

    def delete_item(self, **kwargs: Any) -> dict[str, Any]:
        podcast_id = kwargs["Key"]["id"]
        owner = kwargs["ExpressionAttributeValues"][":u"]
        row = self.rows.get(podcast_id)
        if row is None or row["user_id"] != owner:
            raise AwsError("ConditionalCheckFailedException")
        del self.rows[podcast_id]
        return {}


class FakeDirectory:
    def __init__(self, users: set[str]) -> None:
        self.users = set(users)

    def exists(self, user_id: str) -> bool:
        return user_id in self.users

    def delete(self, user_id: str) -> bool:
        if user_id not in self.users:
            return False
        self.users.remove(user_id)
        return True


# ------------------------------------------------------------------ vector index


def test_vector_index_counts_then_deletes_only_the_users_index() -> None:
    vectors = FakeVectors({index_name(USER): ["a", "b", "c"], index_name(OTHER): ["z"]})
    store = delete_user.VectorIndex(vectors, "bucket")

    assert store.find(USER).count == 3
    assert store.delete(USER) == 3
    assert vectors.deleted == [index_name(USER)]
    assert index_name(OTHER) in vectors.indexes


def test_a_missing_index_is_nothing_to_delete() -> None:
    store = delete_user.VectorIndex(FakeVectors({}), "bucket")

    assert store.find(USER).count == 0
    assert store.delete(USER) == 0


# ------------------------------------------------------------------ audio objects


def _audio_bucket() -> FakeS3:
    prefix = f"audio/{USER}"
    return FakeS3(
        versions=[
            (f"{prefix}/rec-1/source.m4a", "v1"),
            (f"{prefix}/rec-1/record.json", "v1"),
            (f"{prefix}/rec-1/record.json", "v2"),  # an overwritten record
            (f"{prefix}/rec-2/record.json", "v1"),
            (f"audio/{OTHER}/rec-9/source.m4a", "v1"),
        ],
        markers=[(f"{prefix}/rec-3/source.webm", "m1")],
    )


def test_audio_counts_every_version_and_marker_and_names_the_memories() -> None:
    found = delete_user.AudioObjects(_audio_bucket(), "audio-bucket").find(USER)

    assert found.count == 5
    assert found.items == ("rec-1", "rec-2", "rec-3")


def test_audio_delete_removes_every_version_of_only_the_users_objects() -> None:
    s3 = _audio_bucket()
    store = delete_user.AudioObjects(s3, "audio-bucket")

    assert store.delete(USER) == 5
    assert s3.markers == []
    assert s3.versions == [(f"audio/{OTHER}/rec-9/source.m4a", "v1")]
    # Every delete names a version: a bare key would only add a delete marker.
    assert all("VersionId" in item for call in s3.delete_calls for item in call)
    assert store.find(USER).count == 0
    assert store.delete(USER) == 0


def test_audio_delete_batches_at_most_1000_per_call() -> None:
    s3 = FakeS3([(f"audio/{USER}/r/{i}", "v") for i in range(1001)], [])

    assert delete_user.AudioObjects(s3, "b").delete(USER) == 1001
    assert [len(call) for call in s3.delete_calls] == [1000, 1]


def test_audio_delete_raises_when_s3_reports_errors() -> None:
    s3 = _audio_bucket()
    s3.fail_keys = {f"audio/{USER}/rec-2/record.json"}

    with pytest.raises(delete_user.DeletionError, match="AccessDenied"):
        delete_user.AudioObjects(s3, "b").delete(USER)


def test_the_audio_prefix_cannot_reach_another_user() -> None:
    with pytest.raises(ValueError):
        delete_user.AudioObjects(_audio_bucket(), "b").find("")
    with pytest.raises(ValueError):
        delete_user.AudioObjects(_audio_bucket(), "b").find(USER[:-1])


# ------------------------------------------------------------------ podcasts


def _podcasts() -> tuple[FakeTable, FakeS3]:
    table = FakeTable(
        [
            {"id": POD_1, "user_id": USER, "label": "Garden"},
            {"id": POD_2, "user_id": USER, "label": "Travel"},
            {"id": "33333333-3333-4333-8333-333333333333", "user_id": OTHER, "label": "x"},
        ]
    )
    s3 = FakeS3(
        versions=[
            (f"{POD_1}/podcast.wav", "null"),
            (f"{POD_1}/cover.png", "null"),
            (f"{POD_2}/podcast.wav", "null"),
            ("33333333-3333-4333-8333-333333333333/podcast.wav", "null"),
        ],
        markers=[],
    )
    return table, s3


def test_podcasts_are_found_with_their_files() -> None:
    table, s3 = _podcasts()

    found = delete_user.Podcasts(table, s3, "pod-bucket").find(USER)

    assert found.count == 2
    assert found.detail == "podcasts, 3 files"
    assert found.items == (f"{POD_1}  Garden", f"{POD_2}  Travel")


def test_podcast_delete_removes_files_then_rows_of_only_this_user() -> None:
    table, s3 = _podcasts()
    store = delete_user.Podcasts(table, s3, "pod-bucket")

    assert store.delete(USER) == 2
    assert list(table.rows) == ["33333333-3333-4333-8333-333333333333"]
    assert s3.versions == [("33333333-3333-4333-8333-333333333333/podcast.wav", "null")]
    assert store.delete(USER) == 0


def test_a_podcast_row_with_a_malformed_id_is_refused_not_used_as_a_prefix() -> None:
    table = FakeTable([{"id": "", "user_id": USER, "label": "bad"}])

    with pytest.raises(delete_user.DeletionError):
        delete_user.Podcasts(table, FakeS3([], []), "b").delete(USER)


# ------------------------------------------------------------------ supabase account


def test_supabase_account_is_found_and_deleted() -> None:
    directory = FakeDirectory({USER})
    store = delete_user.SupabaseAccount(directory)

    assert store.find(USER).count == 1
    assert store.delete(USER) == 1
    assert store.delete(USER) == 0
    assert store.find(USER).count == 0


# ------------------------------------------------------------------ the run


class FakeStore:
    def __init__(self, label: str, count: int, fail: bool = False) -> None:
        self.label = label
        self.count = count
        self.fail = fail
        self.deletes = 0

    def find(self, user_id: str) -> delete_user.Found:
        return delete_user.Found(self.count, "things")

    def delete(self, user_id: str) -> int:
        self.deletes += 1
        if self.fail:
            raise RuntimeError("boom")
        deleted, self.count = self.count, 0
        return deleted


def test_a_dry_run_deletes_nothing() -> None:
    stores = [FakeStore("a", 3), FakeStore("b", 0)]

    results = delete_user.run(USER, stores, confirm=False)

    assert [s.deletes for s in stores] == [0, 0]
    assert [(r.label, r.found.count, r.deleted) for r in results] == [
        ("a", 3, None),
        ("b", 0, None),
    ]


def test_a_confirmed_run_deletes_and_a_failure_does_not_stop_the_rest() -> None:
    stores = [FakeStore("a", 3, fail=True), FakeStore("b", 2), FakeStore("c", 0)]

    results = delete_user.run(USER, stores, confirm=True)

    assert [s.deletes for s in stores] == [1, 1, 0]  # nothing found, nothing called
    assert results[0].error == "RuntimeError: boom"
    assert results[1].deleted == 2
    assert results[2].deleted == 0


def test_the_account_is_skipped_when_an_earlier_store_failed() -> None:
    directory = FakeDirectory({USER})
    stores = [
        FakeStore("a", 3, fail=True),
        FakeStore("b", 2),
        delete_user.SupabaseAccount(directory),
    ]

    results = delete_user.run(USER, stores, confirm=True)

    assert directory.users == {USER}, "the account must outlive data that is still there"
    account = results[2]
    assert account.deleted is None
    assert account.error is None
    assert account.skipped and "a" in account.skipped
    assert account.found is not None and account.found.count == 1


def test_the_account_is_deleted_when_every_earlier_store_succeeded() -> None:
    directory = FakeDirectory({USER})
    stores = [FakeStore("a", 3), delete_user.SupabaseAccount(directory)]

    results = delete_user.run(USER, stores, confirm=True)

    assert directory.users == set()
    assert results[1].deleted == 1
    assert results[1].skipped is None


def test_the_summary_reports_a_skipped_account() -> None:
    stores = [FakeStore("audio", 1, fail=True), delete_user.SupabaseAccount(FakeDirectory({USER}))]
    results = delete_user.run(USER, stores, confirm=True)

    text = delete_user.summary(results, stack="dev", user_id=USER, confirm=True)

    assert "SKIPPED" in text
    assert "supabase account" in text


def test_the_summary_says_dry_run_and_names_what_is_left() -> None:
    results = delete_user.run(USER, [FakeStore("vector index", 3)], confirm=False)

    text = delete_user.summary(results, stack="dev", user_id=USER, confirm=False)

    assert "DRY RUN" in text
    assert "--yes" in text
    assert "vector index" in text and "3" in text
    assert "Not deleted by this command" in text


def test_the_summary_reports_failures() -> None:
    results = delete_user.run(USER, [FakeStore("audio", 1, fail=True)], confirm=True)

    text = delete_user.summary(results, stack="dev", user_id=USER, confirm=True)

    assert "FAILED" in text and "boom" in text


# ------------------------------------------------------------------ the command


def test_the_stack_must_be_named() -> None:
    with pytest.raises(SystemExit):
        delete_user.parse_args(["--user", USER])


def test_prod_is_refused_without_the_extra_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert delete_user.main(["--user", USER, "--stack", "prod", "--yes"]) == 2
    assert "--allow-prod" in capsys.readouterr().err


def test_a_non_canonical_user_id_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert delete_user.main(["--user", USER.upper(), "--stack", "dev"]) == 2
    assert "UUID" in capsys.readouterr().err


def test_the_command_runs_every_store_and_exits_by_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = [FakeStore("a", 1), FakeStore("b", 1, fail=True)]
    monkeypatch.setattr(delete_user, "build_stores", lambda args: ("operator", stores))
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)

    assert delete_user.main(["--user", USER, "--stack", "dev"]) == 0
    assert [s.deletes for s in stores] == [0, 0]

    assert delete_user.main(["--user", USER, "--stack", "dev", "--yes"]) == 1
    assert "FAILED" in out.getvalue()


def test_stack_names_follow_terraform() -> None:
    names = delete_user.resource_names("dev", "123")

    assert names.vector_bucket == "applepie-dev-vectors-123"
    assert names.audio_bucket == "applepie-dev-audio-123"
    assert names.podcast_bucket == "applepie-dev-podcasts-123"
    assert names.podcast_table == "applepie-dev-podcasts"
    assert names.usage_table == "applepie-dev-usage"


# ------------------------------------------------------------------ usage records


class FakeUsageTable:
    """The usage table: (user_id, record) keys; queries in pages of one."""

    def __init__(self, keys: list[tuple[str, str]]) -> None:
        self.keys = list(keys)

    def query(self, **kwargs: Any) -> dict[str, Any]:
        wanted = kwargs["ExpressionAttributeValues"][":u"]
        matching = [record for user, record in self.keys if user == wanted]
        start = int((kwargs.get("ExclusiveStartKey") or {}).get("n", 0))
        page: dict[str, Any] = {"Items": [{"record": r} for r in matching[start : start + 1]]}
        if start + 1 < len(matching):
            page["LastEvaluatedKey"] = {"n": start + 1}
        return page

    def delete_item(self, **kwargs: Any) -> dict[str, Any]:
        self.keys.remove((kwargs["Key"]["user_id"], kwargs["Key"]["record"]))
        return {}


def test_usage_records_of_only_that_user_are_deleted() -> None:
    table = FakeUsageTable(
        [(USER, "day#2026-12-17"), (USER, "month#2026-12"), (USER, "tier"), (OTHER, "tier")]
    )
    store = delete_user.UsageRecords(table)

    assert store.find(USER).count == 3
    assert store.delete(USER) == 3
    assert table.keys == [(OTHER, "tier")]
    assert store.delete(USER) == 0


# ------------------------------------------------------------------ the audit record


def test_the_audit_log_lives_in_the_xdg_state_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", "/state")
    assert delete_user.audit_log_path() == Path("/state/applepie/delete-user.jsonl")

    monkeypatch.delenv("XDG_STATE_HOME")
    monkeypatch.setenv("HOME", "/home/op")
    assert delete_user.audit_log_path() == Path("/home/op/.local/state/applepie/delete-user.jsonl")


def test_a_confirmed_run_appends_one_audit_record_per_run(
    monkeypatch: pytest.MonkeyPatch, _audit_log_in_tmp: Path
) -> None:
    operator = "arn:aws:iam::123:user/operator"
    stores = [FakeStore("vector index", 3), FakeStore("audio", 1, fail=True)]
    monkeypatch.setattr(delete_user, "build_stores", lambda args: (operator, stores))
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)

    assert delete_user.main(["--user", USER, "--stack", "dev", "--yes"]) == 1
    assert delete_user.main(["--user", USER, "--stack", "dev", "--yes"]) == 1

    lines = _audit_log_in_tmp.read_text().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["operator"] == operator
    assert record["stack"] == "dev"
    assert record["user_id"] == USER
    assert record["timestamp"].endswith("+00:00")
    assert record["stores"] == [
        {"store": "vector index", "found": 3, "deleted": 3, "error": None, "skipped": None},
        {
            "store": "audio",
            "found": 1,
            "deleted": None,
            "error": "RuntimeError: boom",
            "skipped": None,
        },
    ]
    assert str(_audit_log_in_tmp) in out.getvalue()


def test_a_dry_run_writes_no_audit_record(
    monkeypatch: pytest.MonkeyPatch, _audit_log_in_tmp: Path
) -> None:
    monkeypatch.setattr(delete_user, "build_stores", lambda args: ("op", [FakeStore("a", 1)]))
    monkeypatch.setattr("sys.stdout", io.StringIO())

    assert delete_user.main(["--user", USER, "--stack", "dev"]) == 0
    assert not _audit_log_in_tmp.exists()


def test_a_failed_audit_write_is_reported_and_fails_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    monkeypatch.setenv("XDG_STATE_HOME", str(blocker))
    monkeypatch.setattr(delete_user, "build_stores", lambda args: ("op", [FakeStore("a", 1)]))

    assert delete_user.main(["--user", USER, "--stack", "dev", "--yes"]) == 1
    assert "audit" in capsys.readouterr().err
