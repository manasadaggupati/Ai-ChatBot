
"""Tests for the FAQ document retriever and reranker."""

import numpy as np
import pytest

from src import retriever
from src.vector_store import build_vector_store


class FakeEmbeddingModel:
    """Generate predictable embeddings for testing."""

    def encode(self, texts, convert_to_numpy=True):

        embeddings = np.zeros(
            (len(texts), 384),
            dtype="float32"
        )

        for i, text in enumerate(texts):

            text = text.lower()

            if "unrelated" in text:
                embeddings[i][2] = 1.0

            elif "hostel" in text:
                embeddings[i][0] = 0.6
                embeddings[i][1] = 0.8

            else:
                embeddings[i][0] = 1.0

        return embeddings


class FakeCrossEncoder:
    """Generate predictable relevance scores for testing."""

    def predict(self, pairs):

        scores = []

        for query, document in pairs:

            query = query.lower()
            document = document.lower()

            if "hostel" in query and "hostel" in document:
                scores.append(0.95)

            elif "admission" in query and "admission" in document:
                scores.append(0.95)

            else:
                scores.append(0.10)

        return np.array(scores)


@pytest.fixture(autouse=True)
def mock_models(monkeypatch):
    """Replace real models with fake models during testing."""

    monkeypatch.setattr(
        retriever,
        "_get_embedding_model",
        lambda: FakeEmbeddingModel()
    )

    monkeypatch.setattr(
        retriever,
        "_get_reranker",
        lambda: FakeCrossEncoder()
    )


def create_sample_vector_store():
    """Create a sample FAISS vector store."""

    documents = [
        {
            "document_text": (
                "Question: What is the admission process?\n"
                "Answer: Students must qualify through an entrance exam."
            ),
            "source_id": "faq_000",
            "question": "What is the admission process?",
            "answer": "Students must qualify through an entrance exam.",
        },
        {
            "document_text": (
                "Question: Are hostel facilities available?\n"
                "Answer: Yes, hostel facilities are available."
            ),
            "source_id": "faq_001",
            "question": "Are hostel facilities available?",
            "answer": "Yes, hostel facilities are available.",
        },
    ]

    embeddings = np.zeros((2, 384), dtype="float32")

    embeddings[0][0] = 1.0

    embeddings[1][0] = 0.6
    embeddings[1][1] = 0.8

    embedding_result = {
        "embeddings": embeddings,
        "source_ids": ["faq_000", "faq_001"],
        "document_texts": [
            item["document_text"] for item in documents
        ],
        "original_documents": documents,
    }

    return build_vector_store(embedding_result)


def test_successful_retrieval():
    """Retriever should return FAQ documents."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "What is the admission process?",
        store,
        top_k=2
    )

    assert len(results) == 2
    assert "source_id" in results[0]
    assert "similarity_score" in results[0]
    assert "rerank_score" in results[0]


def test_relevant_document_ranked_first():
    """The most relevant admission document should rank first."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "What is the admission process?",
        store,
        top_k=2
    )

    assert results[0]["source_id"] == "faq_000"


def test_hostel_document_ranked_first():
    """The most relevant hostel document should rank first."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "Are hostel facilities available?",
        store,
        top_k=2
    )

    assert results[0]["source_id"] == "faq_001"


def test_empty_query_validation():
    """Empty queries should raise ValueError."""

    store = create_sample_vector_store()

    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve_documents("", store)


def test_whitespace_query_validation():
    """Whitespace-only queries should raise ValueError."""

    store = create_sample_vector_store()

    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve_documents("   ", store)


def test_invalid_query_type():
    """Query must be a string."""

    store = create_sample_vector_store()

    with pytest.raises(TypeError, match="string"):
        retriever.retrieve_documents(123, store)


def test_invalid_vector_store():
    """Invalid vector stores should raise errors."""

    with pytest.raises(TypeError, match="dictionary"):
        retriever.retrieve_documents("admission process", [])

    with pytest.raises(ValueError, match="missing"):
        retriever.retrieve_documents("admission process", {})


def test_invalid_top_k():
    """top_k must be a positive integer."""

    store = create_sample_vector_store()

    with pytest.raises(ValueError, match="positive integer"):
        retriever.retrieve_documents(
            "admission process",
            store,
            top_k=0
        )


def test_top_k_behavior():
    """Retriever should return no more than top_k documents."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "admission process",
        store,
        top_k=1
    )

    assert len(results) == 1


def test_source_id_preservation():
    """Retrieved documents should retain their source IDs."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "hostel facilities",
        store,
        top_k=2
    )

    returned_ids = [item["source_id"] for item in results]

    assert all(
        source_id in ["faq_000", "faq_001"]
        for source_id in returned_ids
    )


def test_similarity_scores_returned():
    """Every result should contain a similarity score."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "admission process",
        store,
        top_k=2
    )

    for result in results:
        assert isinstance(result["similarity_score"], float)


def test_rerank_scores_returned():
    """Every result should contain a reranking score."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "admission process",
        store,
        top_k=2
    )

    for result in results:
        assert isinstance(result["rerank_score"], float)


def test_original_documents_unchanged():
    """Retrieval should not modify stored FAQ documents."""

    store = create_sample_vector_store()

    original_documents = [
        item.copy() for item in store["documents"]
    ]

    retriever.retrieve_documents(
        "admission process",
        store,
        top_k=2
    )

    assert store["documents"] == original_documents


def test_unrelated_query_returns_no_documents():
    """Unrelated queries should be rejected by the similarity filter."""

    store = create_sample_vector_store()

    results = retriever.retrieve_documents(
        "unrelated question about something else",
        store,
        top_k=2
    )

    assert results == []
