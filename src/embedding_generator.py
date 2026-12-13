
"""Generate Sentence Transformer embeddings for FAQ documents.

This is Step 4 of the RAG pipeline.
Each FAQ document is converted into a numeric vector.
"""

import copy

from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Load the model only once and reuse it.
_model = None


def _get_embedding_model():
    """Load and return the Sentence Transformer model."""

    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def generate_embeddings(documents):
    """Generate embeddings for prepared FAQ documents.

    Args:
        documents: List of dictionaries from prepare_documents().

    Returns:
        Dictionary containing:
        - embeddings
        - source_ids
        - document_texts
        - original_documents
    """

    # Step 1: Validate input type.
    if not isinstance(documents, list):
        raise TypeError("documents must be a list of dictionaries.")

    # Step 2: Check whether the list is empty.
    if len(documents) == 0:
        raise ValueError("documents must not be empty.")

    document_texts = []
    source_ids = []

    # Step 3: Extract and validate document information.
    for index, item in enumerate(documents):

        if not isinstance(item, dict):
            raise TypeError(
                f"Document at index {index} must be a dictionary."
            )

        if "document_text" not in item or "source_id" not in item:
            raise ValueError(
                "Each document must include 'document_text' and "
                f"'source_id'. Problem at index {index}."
            )

        text = item["document_text"]

        if text is None or str(text).strip() == "":
            raise ValueError(
                f"Document at index {index} has empty document_text."
            )

        # Validate source ID.
        source_id = item["source_id"]

        if source_id is None or str(source_id).strip() == "":
            raise ValueError(
                f"Document at index {index} has an empty source_id."
            )

        # Store document text and its corresponding source ID.
        document_texts.append(str(text))
        source_ids.append(source_id)

    # Step 4: Load the embedding model.
    model = _get_embedding_model()

    # Step 5: Convert document text into numerical vectors.
    embeddings = model.encode(
        document_texts,
        convert_to_numpy=True
    )

    # Step 6: Validate the number of generated embeddings.
    if len(embeddings) != len(documents):
        raise ValueError(
            "Embedding count does not match document count."
        )

    # Step 7: Validate embedding dimensions.
    if embeddings.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            "Unexpected embedding dimension."
        )

    # Step 8: Return embeddings with their original mappings.
    return {
        "embeddings": embeddings,
        "source_ids": source_ids,
        "document_texts": document_texts,
        "original_documents": copy.deepcopy(documents),
    }
