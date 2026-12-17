"""POST /ingest counts an attempt before storing or spending anything (ADR-0014)."""

from __future__ import annotations

import json
import logging
import wave
from collections.abc import Iterator
from io import BytesIO
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import (
    app,
    create_app,
    get_ingestion_service,
    get_settings,
    get_topic_run_queue,
    get_usage_quota,
)
from app.schemas import IngestResult
from app.usage_quota import QuotaExceededError, QuotaUnavailableError

USER = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
client = TestClient(app)


class FakeService:
    """Everything that stores or costs money happens inside `ingest`."""

    def __init__(self) -> None:
        self.calls = 0

    async def ingest(self, *, metadata: Any, text: Any, audio_file: Any) -> IngestResult:
        self.calls += 1
        return IngestResult(input_id=metadata.input_id, status="indexed", chunks=1)


class FakeQueue:
    def __init__(self) -> None:
        self.calls = 0

    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None:
        self.calls += 1


class FakeQuota:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.consumed: list[tuple[str, dict[str, int]]] = []

    def consume(self, user_id: str, amounts: dict[str, int]) -> None:
        if self.error:
            raise self.error
        self.consumed.append((user_id, dict(amounts)))


@pytest.fixture
def service() -> FakeService:
    return FakeService()


@pytest.fixture
def queue() -> FakeQueue:
    return FakeQueue()


@pytest.fixture
def quota(service: FakeService, queue: FakeQueue) -> Iterator[FakeQuota]:
    fake = FakeQuota()
    app.dependency_overrides[get_ingestion_service] = lambda: service
    app.dependency_overrides[get_topic_run_queue] = lambda: queue
    app.dependency_overrides[get_usage_quota] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


def wav(seconds: float) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8_000)
        output.writeframes(b"\x00\x00" * int(8_000 * seconds))
    return buffer.getvalue()


def post(*, text: str | None = None, audio: bytes | None = None) -> Any:
    metadata = {"input_id": "rec-1", "user_id": USER, "timestamp": "2026-12-17T12:00:00Z"}
    files: dict[str, Any] = {"metadata": (None, json.dumps(metadata))}
    if text is not None:
        files["text"] = (None, text)
    if audio is not None:
        files["audio"] = ("rec.wav", audio, "audio/wav")
    return client.post("/ingest", files=files)


def test_a_recording_counts_as_one_memory_and_its_measured_length(
    quota: FakeQuota, service: FakeService
) -> None:
    assert post(audio=wav(2.5)).status_code == 200

    assert quota.consumed == [(USER, {"memories": 1, "audio_seconds": 3})]
    assert service.calls == 1


def test_text_counts_as_a_memory_only(quota: FakeQuota) -> None:
    assert post(text="hello").status_code == 200

    assert quota.consumed == [(USER, {"memories": 1})]


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (QuotaExceededError("memories", "quota_day"), 429, "memories_quota_day"),
        (QuotaExceededError("audio_seconds", "quota_month"), 429, "audio_seconds_quota_month"),
        (QuotaUnavailableError("down"), 503, "quota_unavailable"),
    ],
)
def test_a_refused_upload_stores_and_spends_nothing(
    quota: FakeQuota,
    service: FakeService,
    queue: FakeQueue,
    error: Exception,
    status: int,
    detail: str,
) -> None:
    quota.error = error

    response = post(audio=wav(1))

    assert (response.status_code, response.json()) == (status, {"detail": detail})
    assert (service.calls, queue.calls) == (0, 0)


def test_an_over_long_recording_is_refused_without_costing_quota(
    quota: FakeQuota, service: FakeService
) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        max_audio_seconds=2, allow_unauthenticated_local=True
    )

    response = post(audio=wav(3))

    assert (response.status_code, response.json()["detail"]) == (
        400,
        "audio exceeds maximum size",
    )
    assert (quota.consumed, service.calls) == ([], 0)


def test_over_long_text_is_refused(quota: FakeQuota, service: FakeService) -> None:
    assert post(text="x" * 20_000).status_code == 200

    response = post(text="x" * 20_001)

    assert (response.status_code, response.json()["detail"]) == (400, "text exceeds maximum length")
    assert service.calls == 1


def test_a_usage_table_without_valid_tiers_stops_startup() -> None:
    with pytest.raises(ValueError):
        Settings(usage_table="usage", usage_tiers="")


def test_an_unmetered_service_says_so(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        create_app(Settings(usage_table=None))

    assert "USAGE_TABLE is not set" in caplog.text
