"""Clean FAQ datasets before they are turned into embeddings.

This module comes after data_loader.py. It trims whitespace, drops
empty rows, and removes exact duplicates. It does not lowercase text,
truncate answers, or drop similar questions that have different answers.
"""

import re

import pandas as pd


REQUIRED_COLUMNS = ["question", "answer"]


def _normalize_faq_text(value):
    """Clean one question or answer string without changing its meaning.

    Steps:
    1. Leave missing values (NaN) unchanged so they can be dropped later.
    2. Convert the value to text.
    3. Treat Windows and old Mac newlines as ``\\n``.
    4. On each line, replace tabs and repeated spaces with one space.
    5. Strip leftover spaces at the start and end of each line.
    6. Join the lines back together so paragraph breaks stay in place.
    7. Strip leftover blank lines at the very start and end.

    The original wording and capitalization are kept.
    """
    if pd.isna(value):
        return value

    text = str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = []
    for line in text.split("\n"):
        # Tabs and runs of spaces become a single space. Newlines are not
        # part of this pattern, so paragraph breaks are not collapsed.
        line = re.sub(r"[ \t]+", " ", line)
        line = line.strip()
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def preprocess_dataset(dataframe):
    """Clean a FAQ DataFrame and return a new DataFrame.

    Required columns are ``question`` and ``answer``. Extra columns are
    kept. The input DataFrame is not modified.

    Args:
        dataframe (pandas.DataFrame): Raw FAQ records.

    Returns:
        pandas.DataFrame: Cleaned copy with usable question/answer rows.

    Raises:
        TypeError: If ``dataframe`` is not a pandas DataFrame.
        ValueError: If required columns are missing, the input has no
            rows, or no usable rows remain after cleaning.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    # Always copy first so later steps cannot change the caller's data.
    cleaned = dataframe.copy()

    missing_columns = [
        name for name in REQUIRED_COLUMNS if name not in cleaned.columns
    ]
    if missing_columns:
        found = ", ".join(cleaned.columns.astype(str)) or "(none)"
        missing = ", ".join(missing_columns)
        raise ValueError(
            f"Missing required column(s): {missing}. Found columns: {found}"
        )

    if cleaned.empty:
        raise ValueError("The dataset has no rows to preprocess.")

    cleaned["question"] = cleaned["question"].map(_normalize_faq_text)
    cleaned["answer"] = cleaned["answer"].map(_normalize_faq_text)

    # Empty text after stripping counts as missing for a FAQ chatbot.
    question_blank = cleaned["question"].isna() | (
        cleaned["question"].astype(str).str.strip() == ""
    )
    answer_blank = cleaned["answer"].isna() | (
        cleaned["answer"].astype(str).str.strip() == ""
    )
    cleaned = cleaned.loc[~question_blank & ~answer_blank]

    # Exact full-row duplicates only. Similar questions with different
    # answers are left in place on purpose.
    cleaned = cleaned.drop_duplicates(keep="first")

    cleaned = cleaned.reset_index(drop=True)

    if cleaned.empty:
        raise ValueError(
            "The dataset has no usable rows after preprocessing."
        )

    return cleaned
