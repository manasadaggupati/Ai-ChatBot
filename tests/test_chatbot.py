
"""Tests for the complete FAQ chatbot pipeline."""

import pandas as pd

from src.chatbot import FAQChatbot


def test_chatbot_initialization(tmp_path):
    """Chatbot should initialize using a valid FAQ dataset."""

    dataset = pd.DataFrame({
        "question": [
            "What is the admission process?",
            "Are hostel facilities available?"
        ],
        "answer": [
            "Students must qualify through an entrance examination.",
            "Yes, hostel facilities are available."
        ]
    })

    file_path = tmp_path / "faq.csv"
    dataset.to_csv(file_path, index=False)

    chatbot = FAQChatbot(str(file_path))

    assert chatbot.vector_store is not None
    assert chatbot.vector_store["index"].ntotal == 2


def test_chatbot_unsupported_question(tmp_path):
    """Unsupported questions should receive the required fallback."""

    dataset = pd.DataFrame({
        "question": [
            "What is the admission process?"
        ],
        "answer": [
            "Students must qualify through an entrance examination."
        ]
    })

    file_path = tmp_path / "faq.csv"
    dataset.to_csv(file_path, index=False)

    chatbot = FAQChatbot(str(file_path))

    result = chatbot.ask(
        "What is the weather like on Mars?"
    )

    assert result["answer"] == (
        "I could not find this information in the provided dataset."
    )

    assert result["sources"] == []
