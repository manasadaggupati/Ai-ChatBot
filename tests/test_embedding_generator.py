"""Tests for src/embedding_generator.py.

These tests call the real all-MiniLM-L6-v2 model through Sentence
Transformers. The first run may download the model. They do not use
FAISS or any external embedding API.
"""

import copy

import numpy as np
import pytest

from src.embedding_generator import EMBEDDING_DIMENSION, generate_embeddings


def _sample_documents():
    """Two FAQ documents in the format returned by prepare_documents()."""
    return [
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


def test_valid_embedding_generation():
    """A valid document list should return embeddings and metadata."""
    result = generate_embeddings(_sample_documents())

    assert isinstance(result, dict)
    assert "embeddings" in result
    assert "source_ids" in result
    assert "document_texts" in result
    assert "original_documents" in result
    assert isinstance(result["embeddings"], np.ndarray)


def test_correct_number_of_embeddings():
    """There should be one embedding vector per input document."""
    documents = _sample_documents()
    result = generate_embeddings(documents)

    assert result["embeddings"].shape[0] == len(documents)
    assert len(result["source_ids"]) == len(documents)
    assert len(result["document_texts"]) == len(documents)
    assert len(result["original_documents"]) == len(documents)


def test_embedding_dimension_is_384():
    """all-MiniLM-L6-v2 embeddings are 384 numbers long."""
    result = generate_embeddings(_sample_documents())

    assert result["embeddings"].shape[1] == EMBEDDING_DIMENSION
    assert result["embeddings"].shape[1] == 384


def test_source_id_mapping_is_preserved():
    """Each embedding row stays tied to the same source_id."""
    documents = _sample_documents()
    result = generate_embeddings(documents)

    assert result["source_ids"] == ["faq_000", "faq_001"]
    assert result["source_ids"][0] == documents[0]["source_id"]
    assert result["source_ids"][1] == documents[1]["source_id"]


def test_document_order_is_preserved():
    """Output lists must follow the original document order."""
    documents = _sample_documents()
    result = generate_embeddings(documents)

    expected_texts = [item["document_text"] for item in documents]
    assert result["document_texts"] == expected_texts
    assert result["original_documents"][0]["source_id"] == "faq_000"
    assert result["original_documents"][1]["source_id"] == "faq_001"


def test_empty_input_validation():
    """An empty list should raise ValueError."""
    with pytest.raises(ValueError, match="empty"):
        generate_embeddings([])


def test_invalid_document_structure_validation():
    """Bad input types and missing fields should raise clear errors."""
    with pytest.raises(TypeError, match="list of dictionaries"):
        generate_embeddings("not a list")

    with pytest.raises(TypeError, match="dictionary"):
        generate_embeddings(["not a dict"])

    missing_text = [{"source_id": "faq_000"}]
    with pytest.raises(ValueError, match="document_text"):
        generate_embeddings(missing_text)

    empty_text = [{"document_text": "   ", "source_id": "faq_000"}]
    with pytest.raises(ValueError, match="empty document_text"):
        generate_embeddings(empty_text)


def test_original_documents_remain_unchanged():
    """generate_embeddings must not edit the caller's document list."""
    documents = _sample_documents()
    snapshot = copy.deepcopy(documents)

    result = generate_embeddings(documents)

    assert documents == snapshot

    # Changing the returned copy must not change the caller's list.
    result["original_documents"][0]["document_text"] = "mutated"
    assert documents[0]["document_text"] == snapshot[0]["document_text"]
