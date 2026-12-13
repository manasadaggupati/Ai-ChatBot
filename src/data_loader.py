"""Load CSV and JSON datasets into pandas DataFrames.

This module is the first step of the RAG chatbot pipeline.
It only reads files from disk. It does not clean data, drop
duplicates, or fill missing values. Those steps belong in
preprocessing.py.
"""

from pathlib import Path

import pandas as pd


# File types this loader currently understands.
SUPPORTED_EXTENSIONS = {".csv", ".json"}


def load_dataset(file_path):
    """Load a CSV or JSON file and return it as a pandas DataFrame.

    The file type is chosen from the path extension (for example
    ``.csv`` or ``.json``). Column names from the original file are
    kept as-is.

    Args:
        file_path (str | Path): Path to the dataset file.

    Returns:
        pandas.DataFrame: The loaded dataset.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path is empty, not a file, uses an
            unsupported format, or the file is empty/invalid.
    """
    # Reject missing or blank paths before we try to open anything.
    if file_path is None or str(file_path).strip() == "":
        raise ValueError("file_path must be a non-empty string or Path.")

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    # Normalize so .CSV and .JSON are treated the same as .csv / .json.
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file format '{extension or '(none)'}'. "
            f"Supported formats: {supported}"
        )

    try:
        if extension == ".csv":
            # Default read_csv keeps the first row as column names.
            dataframe = pd.read_csv(path)
        else:
            # Default read_json infers records vs columns from the file.
            dataframe = pd.read_json(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"The file is empty and cannot be loaded: {path}"
        ) from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"The file is invalid and cannot be loaded: {path}"
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"The file is empty or invalid and cannot be loaded: {path}"
        ) from exc

    # Header-only CSV or JSON [] is valid syntax but has no rows to chat over.
    if dataframe.empty:
        raise ValueError(f"The dataset has no rows: {path}")

    return dataframe
