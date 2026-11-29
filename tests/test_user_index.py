"""The per-user index name and spec (ADR-0003).

The same rule and the same vector are copied into data-ingestion,
story-labeling-api and data-provision-api. If one service derived a different
name, a user's map would come back empty, so each repo pins the same contract
vector here.
"""

from __future__ import annotations

import pytest

from app.user_index import INDEX_SPEC, index_name, require_uuid

# Shared across the three services: a known user id and its expected index.
CONTRACT_USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
CONTRACT_INDEX_NAME = "user-d14581b9f6c0f42d3050e80d04d7cdc7"


def test_index_name_matches_the_shared_contract_vector() -> None:
    assert index_name(CONTRACT_USER_ID) == CONTRACT_INDEX_NAME


def test_index_spec_matches_the_shared_contract() -> None:
    assert INDEX_SPEC.dimension == 1536
    assert INDEX_SPEC.metric == "cosine"
    assert INDEX_SPEC.data_type == "float32"
    assert INDEX_SPEC.non_filterable == ("text", "audio_url", "clustering_description")


def test_different_users_get_different_indexes() -> None:
    other = "0b6f3e1d-2c4a-4f5b-8e9d-7a1c3b5d9e20"
    assert index_name(other) != index_name(CONTRACT_USER_ID)
    assert index_name(other).startswith("user-")
    assert len(index_name(other)) == len("user-") + 32


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "user-123",
        "not-a-uuid",
        # Same UUID, other spellings: each would hash to a different index, so
        # only the canonical lowercase form Supabase issues is accepted.
        "3F1C2A9E-6B7D-4E1A-9C2F-0D5E8B7A6C41",
        "{3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41}",
        "3f1c2a9e6b7d4e1a9c2f0d5e8b7a6c41",
        " 3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41",
    ],
)
def test_anything_but_a_canonical_uuid_is_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        require_uuid(bad)
    with pytest.raises(ValueError):
        index_name(bad)


def test_a_non_string_is_refused() -> None:
    with pytest.raises(ValueError):
        require_uuid(None)  # type: ignore[arg-type]
