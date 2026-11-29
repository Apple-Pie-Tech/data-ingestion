"""An import's chunks, found by their tags in the user's index (ADR-0011).

Imported chunks carry ``source=pdf-import``, ``import_operator`` and
``import_sha256``. S3 Vectors cannot filter a listing, so this pages through the
user's whole index with metadata and keeps the tagged chunks. That reads every
vector's metadata once, which is fine for an operator command.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from importlib import import_module
from typing import Any

_user_index = import_module("app.user_index")
index_name = _user_index.index_name

SOURCE = "pdf-import"
LIST_PAGE_SIZE = 1000
MAX_KEYS_PER_DELETE = 500


@dataclass(frozen=True)
class ImportSummary:
    file_sha256: str
    operator: str
    input_id: str
    chunks: int


class S3VectorImports:
    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    async def list(self, user_id: str) -> list[ImportSummary]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for vector in await self._imported(user_id):
            grouped.setdefault(vector["metadata"]["import_sha256"], []).append(vector)
        return [
            ImportSummary(
                file_sha256=sha,
                operator=str(vectors[0]["metadata"].get("import_operator", "")),
                input_id=str(vectors[0]["metadata"].get("input_id", "")),
                chunks=len(vectors),
            )
            for sha, vectors in grouped.items()
        ]

    async def keys_of(self, user_id: str, file_sha256: str) -> list[str]:
        return [
            vector["key"]
            for vector in await self._imported(user_id)
            if vector["metadata"]["import_sha256"] == file_sha256
        ]

    async def delete_keys(self, user_id: str, keys: list[str]) -> None:
        index = index_name(user_id)
        for start in range(0, len(keys), MAX_KEYS_PER_DELETE):
            await asyncio.to_thread(
                self._client.delete_vectors,
                vectorBucketName=self._bucket,
                indexName=index,
                keys=keys[start : start + MAX_KEYS_PER_DELETE],
            )

    async def _imported(self, user_id: str) -> list[dict[str, Any]]:
        return [
            vector
            for vector in await self._all(user_id)
            if vector.get("metadata", {}).get("source") == SOURCE
            and "import_sha256" in vector.get("metadata", {})
        ]

    async def _all(self, user_id: str) -> list[dict[str, Any]]:
        index = index_name(user_id)
        vectors: list[dict[str, Any]] = []
        token: str | None = None
        while True:
            request: dict[str, Any] = {
                "vectorBucketName": self._bucket,
                "indexName": index,
                "maxResults": LIST_PAGE_SIZE,
                "returnMetadata": True,
                "returnData": False,
            }
            if token:
                request["nextToken"] = token
            try:
                response = await asyncio.to_thread(self._client.list_vectors, **request)
            except Exception as exc:
                if _error_code(exc) == "NotFoundException":
                    return []  # No index yet: the user has never stored anything.
                raise
            vectors.extend(response.get("vectors", []))
            token = response.get("nextToken")
            if not token:
                return vectors


def _error_code(exc: BaseException) -> str | None:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    error = response.get("Error")
    return error.get("Code") if isinstance(error, dict) else None
