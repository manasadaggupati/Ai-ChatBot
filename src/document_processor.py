"""Turn cleaned FAQ rows into searchable text documents.

This is Step 3 of the RAG pipeline. Sentence Transformers cannot search
a raw table. Each record is turned into one text unit that still keeps
the original question, answer, and a source id for later retrieval.
"""

import pandas as pd


REQUIRED_COLUMNS = ["question", "answer"]


def _build_document_text(question, answer):
    """Combine one FAQ pair into the searchable text format.

    The two-line layout keeps question and answer easy to read when the
    retriever later shows source records to the user.
    """
    return f"Question: {question}\nAnswer: {answer}"


def prepare_documents(dataframe):
    """Convert a FAQ DataFrame into a list of searchable documents.

    One FAQ row becomes one document. Short records are not split into
    chunks. Long answers are kept in full.

    Args:
        dataframe (pandas.DataFrame): Preprocessed FAQ records. Must
            include ``question`` and ``answer`` columns.

    Returns:
        list[dict]: Each dictionary contains:
            - document_text (str): Combined searchable text.
            - source_id (str): Unique id for this document.
            - record_index: Original DataFrame index for that row.
            - question (str): Original question text.
            - answer (str): Original answer text.

    Raises:
        TypeError: If ``dataframe`` is not a pandas DataFrame.
        ValueError: If required columns are missing or there are no rows.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    # Copy so later reads cannot change the caller's table.
    working = dataframe.copy()

    missing_columns = [
        name for name in REQUIRED_COLUMNS if name not in working.columns
    ]
    if missing_columns:
        found = ", ".join(working.columns.astype(str)) or "(none)"
        missing = ", ".join(missing_columns)
        raise ValueError(
            f"Missing required column(s): {missing}. Found columns: {found}"
        )

    if working.empty:
        raise ValueError("The dataset has no rows to convert into documents.")

    documents = []
    for position, (record_index, row) in enumerate(working.iterrows()):
        question = row["question"]
        answer = row["answer"]

        # source_id is unique even if the DataFrame index is reused.
        source_id = f"faq_{position:03d}"

        documents.append(
            {
                "document_text": _build_document_text(question, answer),
                "source_id": source_id,
                "record_index": record_index,
                "question": question,
                "answer": answer,
            }
        )

    return documents
