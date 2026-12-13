"""Tests for src/vector_store.py.

These tests use small handmade 384-d vectors so they do not need to
reload Sentence Transformers. They still use a real FAISS index.
"""

import copy

import numpy as np
import pytest

from src.vector_store import build_vector_store, search_similar_documents


EMBEDDING_DIMENSION = 384


def _unit_vector(hot_index):
    """Make a 384-d vector with a 1.0 in one place and 0.0 elsewhere."""
    vector = np.zeros(EMBEDDING_DIMENSION, dtype="float32")
    vector[hot_index] = 1.0
    return vector


def _sample_embedding_result():
    """Build a fake generate_embeddings() result with two FAQs."""
    embeddings = np.vstack(
        [
            _unit_vector(0),
            _unit_vector(1),
        ]
    )
    documents = [
        {
            "document_text": (
                "Question: What is the admission process?\n"
                "Answer: Students must qualify through the entrance examination."
            ),
            "source_id": "faq_000",
            "record_index": 0,
            "question": "What is the admission process?",
            "answer": "Students must qualify through the entrance examination.",
        },
        {
            "document_text": (
                "Question: Does the college provide hostel facilities?\n"
                "Answer: Yes, hostel facilities are available."
            ),
            "source_id": "faq_001",
            "record_index": 1,
            "question": "Does the college provide hostel facilities?",
            "answer": "Yes, hostel facilities are available.",
        },
    ]
    return {
        "embeddings": embeddings,
        "source_ids": ["faq_000", "faq_001"],
        "document_texts": [item["document_text"] for item in documents],
        "original_documents": documents,
    }


def test_successful_faiss_index_creation():
    """build_vector_store should create an IndexFlatIP index."""
    store = build_vector_store(_sample_embedding_result())

    assert "index" in store
    assert store["index"].ntotal > 0
    assert hasattr(store["index"], "search")


def test_correct_number_of_vectors_stored():
    """The index should hold one vector per FAQ embedding."""
    embedding_result = _sample_embedding_result()
    store = build_vector_store(embedding_result)

    assert store["index"].ntotal == len(embedding_result["embeddings"])
    assert len(store["documents"]) == store["index"].ntotal


def test_correct_embedding_dimension():
    """The FAISS index dimension must stay 384."""
    store = build_vector_store(_sample_embedding_result())

    assert store["index"].d == EMBEDDING_DIMENSION


def test_source_id_mapping_preserved():
    """FAISS row numbers must line up with the original source ids."""
    store = build_vector_store(_sample_embedding_result())

    assert store["source_ids"][0] == "faq_000"
    assert store["source_ids"][1] == "faq_001"
    assert store["documents"][0]["source_id"] == "faq_000"
    assert store["documents"][1]["source_id"] == "faq_001"


def test_similarity_search_returns_expected_matching_document():
    """A query equal to the first vector should retrieve faq_000 first."""
    store = build_vector_store(_sample_embedding_result())
    query = _unit_vector(0)

    matches = search_similar_documents(
        store["index"],
        store["documents"],
        query,
        top_k=1,
    )

    assert len(matches) == 1
    assert matches[0]["source_id"] == "faq_000"
    assert "admission process" in matches[0]["document_text"]


def test_similarity_scores_are_returned():
    """Each match should include a numeric similarity_score."""
    store = build_vector_store(_sample_embedding_result())
    matches = search_similar_documents(
        store["index"],
        store["documents"],
        _unit_vector(0),
        top_k=2,
    )

    assert len(matches) == 2
    for match in matches:
        assert "similarity_score" in match
        assert isinstance(match["similarity_score"], float)

    # Identical unit vectors have cosine similarity 1.0.
    assert matches[0]["similarity_score"] == pytest.approx(1.0, abs=1e-5)
    assert matches[0]["similarity_score"] >= matches[1]["similarity_score"]


def test_invalid_top_k_validation():
    """top_k must be an integer of at least 1."""
    store = build_vector_store(_sample_embedding_result())

    with pytest.raises(ValueError, match="top_k"):
        search_similar_documents(
            store["index"],
            store["documents"],
            _unit_vector(0),
            top_k=0,
        )

    with pytest.raises(ValueError, match="top_k"):
        search_similar_documents(
            store["index"],
            store["documents"],
            _unit_vector(0),
            top_k=-3,
        )

    with pytest.raises(TypeError, match="top_k"):
        search_similar_documents(
            store["index"],
            store["documents"],
            _unit_vector(0),
            top_k=1.5,
        )


def test_empty_input_validation():
    """Empty or incomplete embedding_result values should raise errors."""
    with pytest.raises(TypeError, match="dictionary"):
        build_vector_store("not a dict")

    empty_embeddings = {
        "embeddings": np.zeros((0, EMBEDDING_DIMENSION), dtype="float32"),
        "source_ids": [],
        "document_texts": [],
        "original_documents": [],
    }
    with pytest.raises(ValueError, match="empty"):
        build_vector_store(empty_embeddings)

    missing_keys = {"embeddings": np.zeros((1, EMBEDDING_DIMENSION))}
    with pytest.raises(ValueError, match="missing key"):
        build_vector_store(missing_keys)


def test_original_embeddings_remain_unchanged():
    """L2 normalization must not rewrite the caller's embedding array."""
    embedding_result = _sample_embedding_result()
    original_embeddings = embedding_result["embeddings"]
    snapshot = original_embeddings.copy()

    build_vector_store(embedding_result)

    np.testing.assert_array_equal(original_embeddings, snapshot)


def test_original_documents_remain_unchanged():
    """build_vector_store and search must not edit the caller's documents."""
    embedding_result = _sample_embedding_result()
    snapshot = copy.deepcopy(embedding_result["original_documents"])

    store = build_vector_store(embedding_result)
    matches = search_similar_documents(
        store["index"],
        store["documents"],
        _unit_vector(0),
        top_k=1,
    )

    assert embedding_result["original_documents"] == snapshot

    matches[0]["document_text"] = "mutated"
    store["documents"][0]["question"] = "mutated"
    assert embedding_result["original_documents"] == snapshot
