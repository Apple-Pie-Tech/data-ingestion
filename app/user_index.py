"""Which S3 Vectors index holds a user's chunks (ADR-0003).

Each user has their own index, named ``user-`` + ``sha256(user_id)[:32]``.
This module is the only way this service names one. The same code lives in
story-labeling-api and data-provision-api, pinned by the same contract vector
in each repo's tests/test_user_index.py: if the three disagreed, a user's map
would come back empty.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass

INDEX_NAME_PREFIX = "user-"
_HASH_CHARS = 32


@dataclass(frozen=True)
class IndexSpec:
    dimension: int
    metric: str
    non_filterable: tuple[str, ...]
    data_type: str = "float32"


# Fixed when an index is created and not changeable afterwards: AWS documents
# that a non-filterable key cannot be made filterable later. `text` alone can
# exceed the filterable-metadata cap, hence the list.
INDEX_SPEC = IndexSpec(
    dimension=1536,
    metric="cosine",
    non_filterable=("text", "audio_url", "clustering_description"),
)


def require_uuid(user_id: str) -> str:
    """Return ``user_id`` if it is a canonical lowercase UUID, else raise ValueError.

    Canonical only: an uppercase or braced spelling of the same UUID would hash
    to a different index, splitting one user's data in two.
    """
    if not isinstance(user_id, str):
        raise ValueError("user_id must be a UUID string")
    try:
        parsed = uuid.UUID(user_id)
    except ValueError as exc:
        raise ValueError("user_id must be a UUID") from exc
    if str(parsed) != user_id:
        raise ValueError("user_id must be a canonical lowercase UUID")
    return user_id


def index_name(user_id: str) -> str:
    """The only way any service names a user's index."""
    require_uuid(user_id)
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
    return INDEX_NAME_PREFIX + digest[:_HASH_CHARS]
