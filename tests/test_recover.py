from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from app.cli import recover
from app.memory_records import MemoryRecord

USER = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"


def _record(input_id: str, status: str, **extra: Any) -> MemoryRecord:
    return MemoryRecord(
        input_id=input_id,
        user_id=USER,
        timestamp="2026-12-03T10:00:00+00:00",
        status=status,  # type: ignore[arg-type]
        source="audio" if extra.get("audio_key") else "text",
        received_at="t",
        updated_at="t",
        **extra,
    )


@dataclass
class Result:
    chunks: int


class FakeStore:
    def __init__(self) -> None:
        self.reads: list[str] = []

    async def list_records(self, user_id: str) -> list[Any]:
        return []

    async def read_object(self, object_key: str) -> bytes:
        self.reads.append(object_key)
        return b"kept-audio"


class FakeService:
    def __init__(self, chunks: int = 2, fail_for: set[str] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._chunks = chunks
        self._fail_for = fail_for or set()

    async def ingest(self, **kwargs: Any) -> Result:
        self.calls.append(kwargs)
        if kwargs["metadata"].input_id in self._fail_for:
            raise RuntimeError("gradium down")
        return Result(self._chunks)


class FakeChunks:
    def __init__(self) -> None:
        self.deleted: list[list[str]] = []

    async def delete_keys(self, user_id: str, keys: list[str]) -> None:
        self.deleted.append(keys)


class FakeQueue:
    def __init__(self) -> None:
        self.runs: list[str] = []

    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None:
        self.runs.append(input_id)


def test_select_defaults_to_everything_not_indexed() -> None:
    records = [_record("a", "indexed"), _record("b", "failed"), _record("c", "received")]

    assert [r.input_id for r in recover.select(records, everything=False, input_id=None)] == [
        "b",
        "c",
    ]
    assert len(recover.select(records, everything=True, input_id=None)) == 3
    assert [r.input_id for r in recover.select(records, everything=False, input_id="a")] == ["a"]


def test_chunk_key_matches_ingest() -> None:
    import uuid

    from app.vector_store import S3VectorStore  # noqa: F401  (the contract lives there)

    assert recover.chunk_key("rec-1", 3) == str(uuid.uuid5(uuid.NAMESPACE_URL, "rec-1:3"))


@pytest.mark.asyncio
async def test_audio_memories_are_reprocessed_from_the_kept_audio() -> None:
    store, service, chunks, queue = FakeStore(), FakeService(), FakeChunks(), FakeQueue()
    record = _record(
        "rec-1",
        "failed",
        audio_key="audio/u/rec-1/source.webm",
        audio_filename="r.webm",
        audio_content_type="audio/webm",
    )

    outcomes = await recover.reprocess(
        [record], store=store, service=service, chunks=chunks, queue=queue, user_id=USER
    )

    assert outcomes == [recover.Outcome("rec-1", True, "2 chunks")]
    assert store.reads == ["audio/u/rec-1/source.webm"]
    call = service.calls[0]
    assert call["text"] is None
    assert call["audio_file"].content == b"kept-audio"
    assert call["audio_file"].content_type == "audio/webm"
    assert call["metadata"].input_id == "rec-1"
    assert len(queue.runs) == 1


@pytest.mark.asyncio
async def test_text_memories_are_reprocessed_from_the_record() -> None:
    service = FakeService()

    await recover.reprocess(
        [_record("t-1", "received", transcript="hello pie")],
        store=FakeStore(),
        service=service,
        chunks=FakeChunks(),
        queue=FakeQueue(),
        user_id=USER,
    )

    assert service.calls[0]["text"] == "hello pie"
    assert service.calls[0]["audio_file"] is None


@pytest.mark.asyncio
async def test_chunks_past_the_new_count_are_deleted() -> None:
    chunks = FakeChunks()

    await recover.reprocess(
        [_record("t-1", "indexed", transcript="x", chunks=4)],
        store=FakeStore(),
        service=FakeService(chunks=2),
        chunks=chunks,
        queue=FakeQueue(),
        user_id=USER,
    )

    assert chunks.deleted == [[recover.chunk_key("t-1", 2), recover.chunk_key("t-1", 3)]]


@pytest.mark.asyncio
async def test_one_failure_does_not_stop_the_rest_and_no_run_when_none_succeed() -> None:
    queue = FakeQueue()
    service = FakeService(fail_for={"a"})

    outcomes = await recover.reprocess(
        [_record("a", "failed", transcript="x"), _record("b", "failed", transcript="y")],
        store=FakeStore(),
        service=service,
        chunks=FakeChunks(),
        queue=queue,
        user_id=USER,
    )

    assert [o.ok for o in outcomes] == [False, True]
    assert "gradium down" in outcomes[0].detail
    assert len(queue.runs) == 1

    queue = FakeQueue()
    await recover.reprocess(
        [_record("a", "failed", transcript="x")],
        store=FakeStore(),
        service=FakeService(fail_for={"a"}),
        chunks=FakeChunks(),
        queue=queue,
        user_id=USER,
    )
    assert queue.runs == []


@pytest.mark.asyncio
async def test_a_record_with_nothing_kept_is_reported_not_ingested() -> None:
    service = FakeService()

    outcomes = await recover.reprocess(
        [_record("x", "failed")],
        store=FakeStore(),
        service=service,
        chunks=FakeChunks(),
        queue=FakeQueue(),
        user_id=USER,
    )

    assert outcomes[0].ok is False
    assert service.calls == []


def test_all_and_input_id_need_reprocess() -> None:
    with pytest.raises(SystemExit):
        recover.parse_args(["--user", USER, "--list", "--all"])
