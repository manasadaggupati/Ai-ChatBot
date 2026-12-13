"""Tests for src/data_loader.py.

Each test writes a tiny sample file into pytest's tmp_path folder.
tmp_path is a disposable directory unique to that test, so nothing
is left behind in the real project.
"""

import pandas as pd
import pytest

from src.data_loader import load_dataset


def test_load_valid_csv(tmp_path):
    """A well-formed CSV should load as a pandas DataFrame."""
    # Create a temporary CSV with a header row and one data row.
    csv_file = tmp_path / "faqs.csv"
    csv_file.write_text(
        "question,answer\nWhat is RAG?,Retrieval Augmented Generation\n",
        encoding="utf-8",
    )

    dataframe = load_dataset(csv_file)

    # The result must be a DataFrame with the row we wrote.
    assert isinstance(dataframe, pd.DataFrame)
    assert len(dataframe) == 1
    assert dataframe.iloc[0]["question"] == "What is RAG?"
    assert dataframe.iloc[0]["answer"] == "Retrieval Augmented Generation"


def test_load_valid_json(tmp_path):
    """A well-formed JSON list of records should load as a DataFrame."""
    # JSON array of objects is the usual table-like format.
    json_file = tmp_path / "faqs.json"
    json_file.write_text(
        '[{"question": "What is FAISS?", "answer": "A vector search library"}]',
        encoding="utf-8",
    )

    dataframe = load_dataset(json_file)

    assert isinstance(dataframe, pd.DataFrame)
    assert len(dataframe) == 1
    assert dataframe.iloc[0]["question"] == "What is FAISS?"
    assert dataframe.iloc[0]["answer"] == "A vector search library"


def test_preserves_original_column_names(tmp_path):
    """Column names from the file must not be renamed or lowercased."""
    # Use mixed-case names with spaces so we can tell if they were changed.
    csv_file = tmp_path / "columns.csv"
    csv_file.write_text(
        "Question Text,Answer Text\nHello,World\n",
        encoding="utf-8",
    )

    dataframe = load_dataset(csv_file)

    assert list(dataframe.columns) == ["Question Text", "Answer Text"]


def test_missing_file_raises_file_not_found(tmp_path):
    """A path that does not exist should raise FileNotFoundError."""
    missing_file = tmp_path / "does_not_exist.csv"

    # pytest.raises checks that this exact exception type is raised.
    with pytest.raises(FileNotFoundError):
        load_dataset(missing_file)


def test_unsupported_extension_raises_value_error(tmp_path):
    """Files that are not .csv or .json should raise ValueError."""
    # The file exists, but the extension is not supported.
    text_file = tmp_path / "notes.txt"
    text_file.write_text("this is not a dataset", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(text_file)


def test_empty_csv_raises_value_error(tmp_path):
    """A completely empty CSV (zero bytes) should raise ValueError."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        load_dataset(empty_csv)


def test_empty_dataset_raises_value_error(tmp_path):
    """A file that parses but has no data rows should raise ValueError.

    Example: a CSV with only a header, or JSON [].
    That is different from a zero-byte file: the syntax is valid,
    but there is nothing for the chatbot to retrieve.
    """
    header_only_csv = tmp_path / "headers_only.csv"
    header_only_csv.write_text("question,answer\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no rows"):
        load_dataset(header_only_csv)

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="no rows"):
        load_dataset(empty_json)
