"""Tests for src/preprocessing.py.

These tests build tiny DataFrames in memory. They do not write over
the real FAQ file in data/faq_data_cleaned.csv.
"""

import pandas as pd
import pytest

from src.preprocessing import preprocess_dataset


def test_valid_dataframe_preprocessing():
    """A normal FAQ table should come back as a cleaned DataFrame."""
    raw = pd.DataFrame(
        {
            "question": ["What is RAG?"],
            "answer": ["Retrieval Augmented Generation"],
        }
    )

    cleaned = preprocess_dataset(raw)

    assert isinstance(cleaned, pd.DataFrame)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["question"] == "What is RAG?"
    assert cleaned.iloc[0]["answer"] == "Retrieval Augmented Generation"


def test_original_dataframe_remains_unchanged():
    """preprocess_dataset must work on a copy, not the caller's table."""
    raw = pd.DataFrame(
        {
            "question": ["  What is FAISS?  "],
            "answer": ["  A vector search library  "],
        }
    )
    snapshot = raw.copy()

    preprocess_dataset(raw)

    # The original values, including extra spaces, must still be there.
    pd.testing.assert_frame_equal(raw, snapshot)


def test_missing_required_columns():
    """A table without question or answer should raise ValueError."""
    missing_answer = pd.DataFrame({"question": ["What is RAG?"]})
    with pytest.raises(ValueError, match="Missing required column"):
        preprocess_dataset(missing_answer)

    missing_question = pd.DataFrame({"answer": ["A short answer"]})
    with pytest.raises(ValueError, match="Missing required column"):
        preprocess_dataset(missing_question)


def test_leading_and_trailing_whitespace_removal():
    """Spaces at the start or end of a field should be stripped."""
    raw = pd.DataFrame(
        {
            "question": ["  What is RAG?  "],
            "answer": ["\tRetrieval Augmented Generation\n"],
        }
    )

    cleaned = preprocess_dataset(raw)

    assert cleaned.iloc[0]["question"] == "What is RAG?"
    assert cleaned.iloc[0]["answer"] == "Retrieval Augmented Generation"


def test_repeated_spaces_and_tabs_normalization():
    """Runs of spaces or tabs inside a line become a single space."""
    raw = pd.DataFrame(
        {
            "question": ["What    is\t\tRAG?"],
            "answer": ["Retrieval    Augmented\tGeneration"],
        }
    )

    cleaned = preprocess_dataset(raw)

    assert cleaned.iloc[0]["question"] == "What is RAG?"
    assert cleaned.iloc[0]["answer"] == "Retrieval Augmented Generation"


def test_missing_values_removal():
    """Rows with NaN in question or answer should be dropped."""
    raw = pd.DataFrame(
        {
            "question": ["What is RAG?", None, "What is FAISS?"],
            "answer": ["A retrieval method", "An orphan answer", None],
        }
    )

    cleaned = preprocess_dataset(raw)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["question"] == "What is RAG?"


def test_empty_strings_removal():
    """Blank or whitespace-only questions and answers should be dropped."""
    raw = pd.DataFrame(
        {
            "question": ["What is RAG?", "   ", "What is FAISS?"],
            "answer": ["A retrieval method", "Still an answer", "   "],
        }
    )

    cleaned = preprocess_dataset(raw)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["question"] == "What is RAG?"


def test_duplicate_row_removal():
    """Exact duplicate rows should be reduced to one copy."""
    raw = pd.DataFrame(
        {
            "question": ["What is RAG?", "What is RAG?", "What is FAISS?"],
            "answer": [
                "Retrieval Augmented Generation",
                "Retrieval Augmented Generation",
                "A vector search library",
            ],
        }
    )

    cleaned = preprocess_dataset(raw)

    # Two unique FAQs remain. The similar-but-different case is below.
    assert len(cleaned) == 2

    # Same question with a different answer must not be auto-removed.
    similar_questions = pd.DataFrame(
        {
            "question": ["What is RAG?", "What is RAG?"],
            "answer": [
                "Retrieval Augmented Generation",
                "A method that retrieves documents then generates an answer",
            ],
        }
    )
    kept = preprocess_dataset(similar_questions)
    assert len(kept) == 2


def test_preservation_of_other_columns():
    """Extra columns and original names should survive cleaning."""
    raw = pd.DataFrame(
        {
            "question": ["  What is RAG?  "],
            "answer": ["  A retrieval method  "],
            "source": ["handbook"],
            "Topic Area": ["admissions"],
        }
    )

    cleaned = preprocess_dataset(raw)

    assert list(cleaned.columns) == [
        "question",
        "answer",
        "source",
        "Topic Area",
    ]
    assert cleaned.iloc[0]["source"] == "handbook"
    assert cleaned.iloc[0]["Topic Area"] == "admissions"


def test_preservation_of_meaningful_paragraph_breaks():
    """Blank lines between paragraphs should not be flattened away."""
    raw = pd.DataFrame(
        {
            "question": ["How do I apply?"],
            "answer": ["First sentence.\n\nSecond    sentence.\tKeep this paragraph."],
        }
    )

    cleaned = preprocess_dataset(raw)
    answer = cleaned.iloc[0]["answer"]

    assert "\n\n" in answer
    assert answer == "First sentence.\n\nSecond sentence. Keep this paragraph."


def test_long_answer_preservation():
    """Long answers must not be truncated."""
    long_answer = "A" * 2838
    raw = pd.DataFrame(
        {
            "question": ["What is in the academic calendar?"],
            "answer": [long_answer],
        }
    )

    cleaned = preprocess_dataset(raw)

    assert cleaned.iloc[0]["answer"] == long_answer
    assert len(cleaned.iloc[0]["answer"]) == 2838


def test_empty_dataframe_handling():
    """Empty input, or input that cleans to nothing, should raise ValueError."""
    empty_with_columns = pd.DataFrame(columns=["question", "answer"])
    with pytest.raises(ValueError, match="no rows"):
        preprocess_dataset(empty_with_columns)

    only_blank_rows = pd.DataFrame(
        {
            "question": ["   ", None],
            "answer": ["", "   "],
        }
    )
    with pytest.raises(ValueError, match="no usable rows"):
        preprocess_dataset(only_blank_rows)
