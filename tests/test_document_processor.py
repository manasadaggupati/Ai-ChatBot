"""Tests for src/document_processor.py.

These tests use small in-memory DataFrames. They do not change
data/faq_data_cleaned.csv or any other project module.
"""

import pandas as pd
import pytest

from src.document_processor import prepare_documents


def _sample_faq_frame():
    """Build a tiny FAQ table used by several tests."""
    return pd.DataFrame(
        {
            "question": [
                "What is the admission process?",
                "Does the college provide hostel facilities?",
            ],
            "answer": [
                "Students must qualify through the entrance examination.",
                "Yes, hostel facilities are available.",
            ],
        }
    )


def test_valid_document_preparation():
    """A valid FAQ table should become a list of document dictionaries."""
    documents = prepare_documents(_sample_faq_frame())

    assert isinstance(documents, list)
    assert len(documents) > 0
    first = documents[0]
    assert "document_text" in first
    assert "source_id" in first
    assert "question" in first
    assert "answer" in first
    assert "record_index" in first


def test_correct_question_answer_combination():
    """Each document must use the Question:/Answer: searchable format."""
    documents = prepare_documents(_sample_faq_frame())
    expected = (
        "Question: What is the admission process?\n"
        "Answer: Students must qualify through the entrance examination."
    )

    assert documents[0]["document_text"] == expected
    assert documents[0]["question"] == "What is the admission process?"
    assert (
        documents[0]["answer"]
        == "Students must qualify through the entrance examination."
    )


def test_correct_document_count():
    """There should be exactly one document per FAQ row."""
    raw = _sample_faq_frame()
    documents = prepare_documents(raw)

    assert len(documents) == len(raw)


def test_source_id_preservation():
    """Each document should keep a source id and original row index."""
    raw = _sample_faq_frame()
    documents = prepare_documents(raw)

    assert documents[0]["source_id"] == "faq_000"
    assert documents[1]["source_id"] == "faq_001"
    assert documents[0]["record_index"] == raw.index[0]
    assert documents[1]["record_index"] == raw.index[1]


def test_original_dataframe_unchanged():
    """prepare_documents must not edit the caller's DataFrame."""
    raw = _sample_faq_frame()
    snapshot = raw.copy()

    prepare_documents(raw)

    pd.testing.assert_frame_equal(raw, snapshot)


def test_missing_required_columns():
    """Missing question or answer columns should raise ValueError."""
    missing_answer = pd.DataFrame({"question": ["What is RAG?"]})
    with pytest.raises(ValueError, match="Missing required column"):
        prepare_documents(missing_answer)

    missing_question = pd.DataFrame({"answer": ["A short answer"]})
    with pytest.raises(ValueError, match="Missing required column"):
        prepare_documents(missing_question)


def test_empty_dataframe():
    """An empty table with the right columns should raise ValueError."""
    empty = pd.DataFrame(columns=["question", "answer"])

    with pytest.raises(ValueError, match="no rows"):
        prepare_documents(empty)


def test_invalid_input():
    """Non-DataFrame values should raise TypeError."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        prepare_documents("not a dataframe")

    with pytest.raises(TypeError, match="pandas DataFrame"):
        prepare_documents([{"question": "Q", "answer": "A"}])

    with pytest.raises(TypeError, match="pandas DataFrame"):
        prepare_documents(None)


def test_long_answer_preservation():
    """Long answers must stay complete inside the document text."""
    long_answer = "A" * 2838
    raw = pd.DataFrame(
        {
            "question": ["What is in the academic calendar?"],
            "answer": [long_answer],
        }
    )

    documents = prepare_documents(raw)

    assert documents[0]["answer"] == long_answer
    assert long_answer in documents[0]["document_text"]
    assert len(documents[0]["answer"]) == 2838


def test_unique_source_ids():
    """Every document source_id in a batch must be unique."""
    raw = pd.DataFrame(
        {
            "question": ["Question one?", "Question two?", "Question three?"],
            "answer": ["Answer one.", "Answer two.", "Answer three."],
        }
    )

    documents = prepare_documents(raw)
    source_ids = [item["source_id"] for item in documents]

    assert len(source_ids) == len(set(source_ids))
    assert source_ids == ["faq_000", "faq_001", "faq_002"]
