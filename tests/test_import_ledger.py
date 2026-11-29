"""Listing and deleting imports by their tags (ADR-0011), on a fake s3vectors client."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import pytest

_ledger = import_module("app.cli.import_ledger")
_import_pdf = import_module("app.cli.import_pdf")
_user_index = import_module("app.user_index")
S3VectorImports = _ledger.S3VectorImports
delete_import = _import_pdf.delete_import
ImportRefused = _import_pdf.ImportRefused
index_name = _user_index.index_name

USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
BUCKET = "applepie-dev-vectors-123456789012"
SHA_A = "a" * 64
SHA_B = "b" * 64
OPERATOR = "arn:aws:iam::123456789012:user/operator"


def chunk(key: str, **metadata: Any) -> dict[str, Any]:
    return {"key": key, "metadata": metadata}


class FakeClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


@dataclass
class FakeS3Vectors:
    vectors: dict[str, list[dict[str, Any]]]
    page_size: int = 2
    deletes: list[list[str]] = field(default_factory=list)

    def list_vectors(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["vectorBucketName"] == BUCKET
        assert kwargs["returnMetadata"] is True
        if kwargs["indexName"] not in self.vectors:
            raise FakeClientError("NotFoundException")
        items = self.vectors[kwargs["indexName"]]
        start = int(kwargs.get("nextToken", 0))
        page = items[start : start + self.page_size]
        response: dict[str, Any] = {"vectors": page}
        if start + self.page_size < len(items):
            response["nextToken"] = str(start + self.page_size)
        return response

    def delete_vectors(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["vectorBucketName"] == BUCKET
        self.deletes.append(kwargs["keys"])
        index = self.vectors[kwargs["indexName"]]
        self.vectors[kwargs["indexName"]] = [v for v in index if v["key"] not in kwargs["keys"]]
        return {}


def user_index() -> list[dict[str, Any]]:
    tags = {"source": "pdf-import", "import_operator": OPERATOR}
    return [
        chunk("a0", import_sha256=SHA_A, input_id="pdf-import-a", **tags),
        chunk("a1", import_sha256=SHA_A, input_id="pdf-import-a", **tags),
        chunk("rec", source="audio", input_id="rec-1"),
        chunk("b0", import_sha256=SHA_B, input_id="pdf-import-b", **tags),
        chunk("centroid", is_centroid=True),
    ]


@dataclass
class FakeQueue:
    sent: list[tuple[str, str]] = field(default_factory=list)

    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None:
        self.sent.append((user_id, input_id))


@pytest.mark.asyncio
async def test_imports_are_listed_by_file_hash_with_operator_and_chunk_count() -> None:
    fake = FakeS3Vectors({index_name(USER_ID): user_index()})

    listed = await S3VectorImports(fake, BUCKET).list(USER_ID)

    assert [(item.file_sha256, item.operator, item.chunks) for item in listed] == [
        (SHA_A, OPERATOR, 2),
        (SHA_B, OPERATOR, 1),
    ]


@pytest.mark.asyncio
async def test_a_user_without_an_index_has_no_imports() -> None:
    fake = FakeS3Vectors({})

    assert await S3VectorImports(fake, BUCKET).list(USER_ID) == []
    assert await S3VectorImports(fake, BUCKET).keys_of(USER_ID, SHA_A) == []


@pytest.mark.asyncio
async def test_deleting_an_import_removes_only_its_chunks_and_asks_for_a_topic_run() -> None:
    fake = FakeS3Vectors({index_name(USER_ID): user_index()})
    queue = FakeQueue()

    deleted = await delete_import(
        user_id=USER_ID, file_sha256=SHA_A, imports=S3VectorImports(fake, BUCKET), queue=queue
    )

    assert deleted == 2
    assert [v["key"] for v in fake.vectors[index_name(USER_ID)]] == ["rec", "b0", "centroid"]
    assert len(queue.sent) == 1 and queue.sent[0][0] == USER_ID


@pytest.mark.asyncio
async def test_deleting_an_unknown_import_writes_nothing() -> None:
    fake = FakeS3Vectors({index_name(USER_ID): user_index()})
    queue = FakeQueue()

    deleted = await delete_import(
        user_id=USER_ID, file_sha256="c" * 64, imports=S3VectorImports(fake, BUCKET), queue=queue
    )

    assert deleted == 0
    assert fake.deletes == []
    assert queue.sent == []


@pytest.mark.asyncio
async def test_delete_refuses_a_non_uuid_user() -> None:
    with pytest.raises(ImportRefused, match="UUID"):
        await delete_import(
            user_id="nope", file_sha256=SHA_A, imports=None, queue=FakeQueue()
        )
