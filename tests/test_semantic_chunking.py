from __future__ import annotations

from importlib import import_module

import numpy as np

_config = import_module("app.config")
_semantic_chunking = import_module("app.semantic_chunking")
_chonkie_base = import_module("chonkie.embeddings.base")

Settings = _config.Settings
SemanticChunkerAdapter = _semantic_chunking.SemanticChunkerAdapter
normalize_text = _semantic_chunking.normalize_text
merge_short_chunks = _semantic_chunking.merge_short_chunks
BaseEmbeddings = _chonkie_base.BaseEmbeddings


class FakeEmbeddings(BaseEmbeddings):
    @property
    def dimension(self) -> int:
        return 2

    def get_tokenizer(self) -> str:
        return "character"

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self._embedding_for_text(text) for text in texts]

    def _embedding_for_text(self, text: str) -> np.ndarray:
        normalized = text.lower()
        if "apple" in normalized or "cinnamon" in normalized or "pastry" in normalized:
            return np.array([1.0, 0.0], dtype=np.float32)
        if "vector" in normalized or "database" in normalized or "embedding" in normalized:
            return np.array([0.0, 1.0], dtype=np.float32)
        return np.array([0.5, 0.5], dtype=np.float32)


def make_settings() -> Settings:
    return Settings(
        bedrock_embeddings_model="cohere.embed-v4:0",
        embedding_model="cohere.embed-v4:0",
        embedding_dim=1536,
    )


def test_topic_boundary_chunking_returns_multiple_chunks_and_preserves_normalized_text() -> None:
    adapter = SemanticChunkerAdapter(
        make_settings(),
        embedding_model=FakeEmbeddings(),
        min_chunk_chars=0,
    )
    transcript = """
    We peeled the apples and mixed them with cinnamon until the filling smelled sweet.

    Then we folded the pastry over the fruit and brushed the crust with butter.
    Finally we baked the apples until the pie bubbled at the edges.

    After dessert, we compared every vector database schema for retrieval quality.
    We measured how each embedding index changed latency during search.
    The team tuned the vector database filters until the queries became predictable.
    """

    chunks = adapter.chunk(transcript)

    assert len(chunks) >= 2
    assert "baked the apples" in chunks[0].text.lower()
    assert any("vector database" in chunk.text.lower() for chunk in chunks[1:])
    assert "".join(chunk.text for chunk in chunks) == normalize_text(transcript)


def test_chunk_metadata_includes_chunk_indices_and_chunking_configuration() -> None:
    adapter = SemanticChunkerAdapter(
        make_settings(),
        embedding_model=FakeEmbeddings(),
    )
    transcript = (
        "Apples and cinnamon baked slowly in the oven until the crust browned. "
        "The vector database benchmark compared recall, latency, and embedding drift across runs."
    )

    chunks = adapter.chunk(transcript)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["provider"] == "chonkie" for chunk in chunks)
    assert all(chunk.metadata["chunker"] == "semantic" for chunk in chunks)
    assert all("similarity_threshold" in chunk.metadata for chunk in chunks)
    assert all("overlap_sentences" in chunk.metadata for chunk in chunks)


def test_chunk_metadata_uses_settings_values_for_chunking_tunables() -> None:
    settings = Settings(
        bedrock_embeddings_model="cohere.embed-v4:0",
        embedding_model="cohere.embed-v4:0",
        embedding_dim=1536,
        semantic_similarity_threshold=0.66,
        min_chunk_chars=123,
        max_chunk_chars=456,
        chunk_overlap_sentences=2,
    )
    adapter = SemanticChunkerAdapter(
        settings,
        embedding_model=FakeEmbeddings(),
    )

    chunks = adapter.chunk("Apples were sweet. Vector databases were fast.")

    assert chunks
    assert all(chunk.metadata["similarity_threshold"] == 0.66 for chunk in chunks)
    assert all(chunk.metadata["overlap_sentences"] == 2 for chunk in chunks)
    assert all(chunk.metadata["min_chunk_chars"] == 123 for chunk in chunks)
    # The maximum is a soft target (merged chunks may exceed it), so it is
    # recorded under a name that says so.
    assert all(chunk.metadata["target_max_chunk_chars"] == 456 for chunk in chunks)
    assert all("max_chunk_chars" not in chunk.metadata for chunk in chunks)


def test_merge_short_chunks_folds_short_chunks_forward_until_long_enough() -> None:
    pieces = ["Yes. ", "Sure, she says. ", "Then we walked to the lab together. "]

    merged = merge_short_chunks(pieces, 20)

    assert merged == ["Yes. Sure, she says. ", "Then we walked to the lab together. "]


def test_merge_short_chunks_folds_a_short_tail_into_the_previous_chunk() -> None:
    merged = merge_short_chunks(["We built a radio from spare parts. ", "Done."], 20)

    assert merged == ["We built a radio from spare parts. Done."]


def test_merge_short_chunks_keeps_a_lone_short_chunk_and_never_loses_text() -> None:
    pieces = ["a. ", "b. ", "c. ", "A much longer closing sentence here."]

    assert merge_short_chunks(["Hi."], 100) == ["Hi."]
    assert "".join(merge_short_chunks(pieces, 10)) == "".join(pieces)


def test_merge_short_chunks_with_zero_minimum_returns_input_unchanged() -> None:
    pieces = ["a. ", "b. "]

    assert merge_short_chunks(pieces, 0) == pieces


def test_adapter_enforces_min_chunk_chars_from_settings() -> None:
    settings = Settings(
        bedrock_embeddings_model="cohere.embed-v4:0",
        embedding_model="cohere.embed-v4:0",
        embedding_dim=1536,
        min_chunk_chars=200,
    )
    adapter = SemanticChunkerAdapter(settings, embedding_model=FakeEmbeddings())
    transcript = (
        "Apples baked slowly. Vector search was fast. Cinnamon filled the kitchen. "
        "The embedding index grew. Pastry cooled on the rack. The database answered. "
        "We ate the apple pie. Latency dropped again."
    )

    chunks = adapter.chunk(transcript)

    assert all(len(chunk.text) >= 200 for chunk in chunks) or len(chunks) == 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert "".join(chunk.text for chunk in chunks) == normalize_text(transcript)


def test_min_chunk_chars_default_is_800() -> None:
    assert Settings(_env_file=None).min_chunk_chars == 800
