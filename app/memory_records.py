"""One JSON record per memory, kept next to its audio: the durable copy.

Ingest writes ``audio/<user_id>/<input_id>/record.json`` before it does any
processing, and updates it once the memory is indexed or has failed. The
vector index is derived data: clustering rewrites it, and S3 Vectors keeps no
versions. The record is what a lost or damaged memory is rebuilt from
(``app/cli/recover.py``): the audio stays in the bucket even when processing
fails, and the transcript is in the record once transcription has succeeded.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal

RecordStatus = Literal["received", "indexed", "failed"]
RECORD_FILENAME = "record.json"
RECORD_VERSION = 1


@dataclass(frozen=True)
class MemoryRecord:
    input_id: str
    user_id: str
    timestamp: str
    status: RecordStatus
    source: str
    received_at: str
    updated_at: str
    audio_key: str | None = None
    audio_filename: str | None = None
    audio_content_type: str | None = None
    transcript: str | None = None
    chunks: int | None = None
    error: str | None = None
    version: int = RECORD_VERSION

    def advanced(self, status: RecordStatus, **changes: Any) -> MemoryRecord:
        return replace(self, status=status, updated_at=utc_now(), **changes)

    def to_json(self) -> bytes:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True).encode("utf-8")

    @classmethod
    def from_json(cls, body: bytes | str) -> MemoryRecord:
        data = json.loads(body)
        known = {name: data[name] for name in cls.__dataclass_fields__ if name in data}
        return cls(**known)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()
