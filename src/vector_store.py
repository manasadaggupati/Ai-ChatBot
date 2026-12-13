
"""Store FAQ embeddings in FAISS and search by cosine similarity.

This is Step 5 of the RAG pipeline.
FAISS stores FAQ embeddings and retrieves similar documents.
"""

import copy

import faiss
import numpy as np


REQUIRED_KEYS = (
    "embeddings",
    "source_ids",
    "document_texts",
    "original_documents",
)


def _copy_embeddings_as_float32(embeddings):
    """Return a float32 copy of embeddings."""

    return np.array(embeddings, dtype="float32", copy=True)


def build_vector_store(embedding_result):
    """Build a FAISS index from generated FAQ embeddings."""

    # Step 1: Validate input type.
    if not isinstance(embedding_result, dict):
        raise TypeError("embedding_result must be a dictionary.")

    # Step 2: Check required keys.
    missing_keys = [
        key for key in REQUIRED_KEYS
        if key not in embedding_result
    ]

    if missing_keys:
        missing = ", ".join(missing_keys)
        raise ValueError(
            f"embedding_result is missing key(s): {missing}"
        )

    # Step 3: Extract the data.
    embeddings = embedding_result["embeddings"]
    source_ids = list(embedding_result["source_ids"])
    document_texts = list(embedding_result["document_texts"])
    documents = copy.deepcopy(
        embedding_result["original_documents"]
    )

    # Step 4: Check for empty embeddings.
    if embeddings is None or len(embeddings) == 0:
        raise ValueError("embeddings must not be empty.")

    # Step 5: Convert embeddings into float32 format.
    vectors = _copy_embeddings_as_float32(embeddings)

    if vectors.ndim != 2:
        raise ValueError(
            "embeddings must be a 2-D array of shape (n, dimension)."
        )

    # Step 6: Validate embedding values.
    if not np.all(np.isfinite(vectors)):
        raise ValueError(
            "Embeddings must contain only finite values."
        )

    # Step 7: Validate mapping lengths.
    if vectors.shape[0] != len(source_ids):
        raise ValueError(
            "The number of embeddings must match source_ids."
        )

    if vectors.shape[0] != len(document_texts):
        raise ValueError(
            "The number of embeddings must match document_texts."
        )

    if vectors.shape[0] != len(documents):
        raise ValueError(
            "The number of embeddings must match original_documents."
        )

    # Step 8: Verify that each document matches its source ID
    # and document text.
    for position, document in enumerate(documents):

        if not isinstance(document, dict):
            raise TypeError(
                f"Document at index {position} must be a dictionary."
            )

        if document.get("source_id") != source_ids[position]:
            raise ValueError(
                f"Source ID mismatch at index {position}."
            )

        if document.get("document_text") != document_texts[position]:
            raise ValueError(
                f"Document text mismatch at index {position}."
            )

    # Step 9: Normalize embeddings.
    # Normalized vectors allow inner product to calculate cosine similarity.
    faiss.normalize_L2(vectors)

    # Step 10: Create the FAISS index.
    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Step 11: Add embeddings to the index.
    index.add(vectors)

    # Step 12: Return the index and document mappings.
    return {
        "index": index,
        "documents": documents,
        "source_ids": source_ids,
        "document_texts": document_texts,
    }


def search_similar_documents(index, documents, query_embedding, top_k=3):
    """Find the most similar FAQ documents using FAISS."""

    # Step 1: Validate the FAISS index.
    if not hasattr(index, "search") or not hasattr(index, "ntotal"):
        raise TypeError("index must be a FAISS index.")

    # Step 2: Validate documents.
    if not isinstance(documents, list):
        raise TypeError("documents must be a list of dictionaries.")

    if index.ntotal == 0:
        raise ValueError("The FAISS index has no vectors to search.")

    if len(documents) != index.ntotal:
        raise ValueError(
            "documents length must match the number of FAISS vectors."
        )

    # Step 3: Validate top_k.
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Step 4: Convert query embedding into float32 format.
    query_vectors = _copy_embeddings_as_float32(query_embedding)

    # Step 5: Ensure query has the correct shape.
    if query_vectors.ndim == 1:
        query_vectors = query_vectors.reshape(1, -1)

    elif query_vectors.ndim != 2 or query_vectors.shape[0] != 1:
        raise ValueError(
            "query_embedding must be a single vector."
        )

    # Step 6: Validate query dimensions.
    if query_vectors.shape[1] != index.d:
        raise ValueError(
            f"Query embedding dimension {query_vectors.shape[1]} "
            f"does not match index dimension {index.d}."
        )

    # Step 7: Validate query numerical values.
    if not np.all(np.isfinite(query_vectors)):
        raise ValueError(
            "Query embedding must contain only finite values."
        )

    # Step 8: Normalize the query vector.
    faiss.normalize_L2(query_vectors)

    # Step 9: Search for the nearest FAQ documents.
    neighbor_count = min(top_k, index.ntotal)

    scores, positions = index.search(
        query_vectors,
        neighbor_count
    )

    # Step 10: Collect matching documents.
    results = []

    for score, position in zip(scores[0], positions[0]):

        if position < 0:
            continue

        matched = copy.deepcopy(documents[int(position)])

        if "source_id" not in matched:
            raise ValueError(
                f"Document at FAISS index {int(position)} "
                "has no source_id."
            )

        matched["similarity_score"] = float(score)

        results.append(matched)

    return results
