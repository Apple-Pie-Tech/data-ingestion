"""After each recording, ingest asks for that user's topic run on the queue (ADR-0006)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from app.labeling_queue import SqsTopicRunQueue

QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/applepie-dev-topic-runs.fifo"
USER_A = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
USER_B = "9b2d7c41-0e5f-4a3b-8c6d-1f2e3a4b5c6d"


class FakeSqs:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def send_message(self, **kwargs: Any) -> dict[str, Any]:
        self.sent.append(kwargs)
        return {"MessageId": "m1"}


@pytest.mark.asyncio
async def test_a_topic_run_is_sent_grouped_by_user_with_ids_only() -> None:
    sqs = FakeSqs()
    queue = SqsTopicRunQueue(QUEUE_URL, region="us-east-1", client=sqs)

    await queue.enqueue_topic_run(user_id=USER_A, input_id="input-1")

    [sent] = sqs.sent
    assert sent["QueueUrl"] == QUEUE_URL
    assert json.loads(sent["MessageBody"]) == {"user_id": USER_A, "input_id": "input-1"}
    # One run per user at a time, users in parallel.
    assert sent["MessageGroupId"] == USER_A
    assert sent["MessageDeduplicationId"] == hashlib.sha256(
        f"{USER_A}:input-1".encode()
    ).hexdigest()


@pytest.mark.asyncio
async def test_only_an_exact_retry_of_the_same_recording_is_deduplicated() -> None:
    sqs = FakeSqs()
    queue = SqsTopicRunQueue(QUEUE_URL, region="us-east-1", client=sqs)

    await queue.enqueue_topic_run(user_id=USER_A, input_id="input-1")
    await queue.enqueue_topic_run(user_id=USER_A, input_id="input-1")
    await queue.enqueue_topic_run(user_id=USER_A, input_id="input-2")
    # Another user's recording that happens to reuse the input id.
    await queue.enqueue_topic_run(user_id=USER_B, input_id="input-1")

    ids = [sent["MessageDeduplicationId"] for sent in sqs.sent]
    assert ids[0] == ids[1]
    assert len({ids[0], ids[2], ids[3]}) == 3


class FlakySqs(FakeSqs):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.attempts = 0
        self._failures = failures

    def send_message(self, **kwargs: Any) -> dict[str, Any]:
        self.attempts += 1
        if self.attempts <= self._failures:
            raise ConnectionError("sqs unavailable")
        return super().send_message(**kwargs)


async def _no_sleep(_seconds: float) -> None:
    return None


@pytest.mark.asyncio
async def test_a_transient_send_failure_is_retried_with_the_same_deduplication_id() -> None:
    sqs = FlakySqs(failures=2)
    queue = SqsTopicRunQueue(QUEUE_URL, region="us-east-1", client=sqs, sleep=_no_sleep)

    await queue.enqueue_topic_run(user_id=USER_A, input_id="input-1")

    assert sqs.attempts == 3
    [sent] = sqs.sent
    assert sent["MessageDeduplicationId"] == hashlib.sha256(
        f"{USER_A}:input-1".encode()
    ).hexdigest()


@pytest.mark.asyncio
async def test_a_send_that_keeps_failing_raises_after_the_last_attempt() -> None:
    sqs = FlakySqs(failures=100)
    queue = SqsTopicRunQueue(QUEUE_URL, region="us-east-1", client=sqs, sleep=_no_sleep)

    with pytest.raises(ConnectionError):
        await queue.enqueue_topic_run(user_id=USER_A, input_id="input-1")

    assert sqs.attempts == 3
    assert sqs.sent == []
