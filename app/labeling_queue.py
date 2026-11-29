"""Ask for a user's topic run after each recording (ADR-0006).

Ingest sends `{user_id, input_id}` -- ids only, never text -- to the SQS FIFO
queue story-labeling-api consumes. The message group is the user id, so SQS
hands out one batch per user at a time (a user's runs never overlap) while
different users run in parallel. The deduplication id is derived from the user
and input id, so only an exact retry of the same send is dropped: a second
recording within SQS's five-minute deduplication window is a new message.
The queue policy lets only the ingest and import roles send. A failed send is
retried with backoff; if it still fails, /ingest answers 503 so the client
retries the (idempotent) ingest.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from importlib import import_module
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# Attempts at this layer, on top of botocore's own retries. The backoff stays
# well under a second in total, so the ingest request still answers promptly.
SEND_ATTEMPTS = 3
SEND_BACKOFF_SECONDS = 0.2


class TopicRunQueue(Protocol):
    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None: ...


class SqsTopicRunQueue:
    def __init__(
        self,
        queue_url: str,
        *,
        region: str,
        client: Any | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._queue_url = queue_url
        self._client = client or import_module("boto3").client("sqs", region_name=region)
        self._sleep = sleep

    async def enqueue_topic_run(self, *, user_id: str, input_id: str) -> None:
        """Send, retrying a failed send with backoff; raise after the last try.

        Every attempt carries the same deduplication id, so a send that reached
        SQS but whose response was lost is not queued twice.
        """
        for attempt in range(1, SEND_ATTEMPTS + 1):
            try:
                await asyncio.to_thread(
                    self._client.send_message,
                    QueueUrl=self._queue_url,
                    MessageBody=json.dumps({"user_id": user_id, "input_id": input_id}),
                    MessageGroupId=user_id,
                    MessageDeduplicationId=_deduplication_id(user_id, input_id),
                )
                return
            except Exception:
                if attempt == SEND_ATTEMPTS:
                    raise
                logger.warning(
                    "topic_run_enqueue_retry input_id=%s attempt=%d", input_id, attempt
                )
                await self._sleep(SEND_BACKOFF_SECONDS * 2 ** (attempt - 1))


def _deduplication_id(user_id: str, input_id: str) -> str:
    # Hashed, not the raw input id: the id is client-chosen, SQS caps it at 128
    # characters of a restricted set, and deduplication is queue-wide, so one
    # user reusing another's input id must not suppress that user's run.
    return hashlib.sha256(f"{user_id}:{input_id}".encode()).hexdigest()
