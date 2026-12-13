
"""Retrieve and rerank relevant FAQ documents."""

from sentence_transformers import SentenceTransformer, CrossEncoder

from src.vector_store import search_similar_documents


MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Initial similarity threshold.
SIMILARITY_THRESHOLD = 0.30

# Initial reranking threshold.
RERANK_SCORE_THRESHOLD = -5.0

_model = None
_reranker = None


def _get_embedding_model():
    """Load the embedding model only once."""

    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def _get_reranker():
    """Load the Cross-Encoder model only once."""

    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)

    return _reranker


def retrieve_documents(query, vector_store, top_k=3):
    """Retrieve FAQ candidates and rerank them by relevance."""

    # Step 1: Validate the query.
    if not isinstance(query, str):
        raise TypeError("query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("query must not be empty.")

    # Step 2: Validate the vector store.
    if not isinstance(vector_store, dict):
        raise TypeError("vector_store must be a dictionary.")

    required_keys = ["index", "documents", "source_ids"]

    for key in required_keys:
        if key not in vector_store:
            raise ValueError(
                f"vector_store is missing required key: {key}"
            )

    # Step 3: Validate top_k.
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    index = vector_store["index"]
    documents = vector_store["documents"]

    if not documents:
        return []

    # Step 4: Generate the query embedding.
    model = _get_embedding_model()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    # Step 5: Retrieve candidate documents from FAISS.
    candidate_k = min(top_k * 3, len(documents))

    candidates = search_similar_documents(
        index=index,
        documents=documents,
        query_embedding=query_embedding,
        top_k=candidate_k
    )

    # Step 6: Apply the initial similarity filter.
    candidates = [
        document
        for document in candidates
        if document.get("similarity_score", 0)
        >= SIMILARITY_THRESHOLD
    ]

    if not candidates:
        return []

    # Step 7: Prepare query-document pairs.
    pairs = [
        [query, document["document_text"]]
        for document in candidates
    ]

    # Step 8: Score candidates using the Cross-Encoder.
    reranker = _get_reranker()

    rerank_scores = reranker.predict(pairs)

    # Step 9: Attach reranking scores.
    reranked_documents = []

    for document, score in zip(candidates, rerank_scores):
        result = document.copy()
        result["rerank_score"] = float(score)
        reranked_documents.append(result)

    # Step 10: Remove documents below the reranking threshold.
    relevant_documents = [
        document
        for document in reranked_documents
        if document["rerank_score"] >= RERANK_SCORE_THRESHOLD
    ]

    # Step 11: Sort by reranking score.
    relevant_documents.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Step 12: Return the best matching documents.
    return relevant_documents[:top_k]
