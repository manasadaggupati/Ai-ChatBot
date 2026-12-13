
"""Streamlit interface for the Academic FAQ Chatbot."""

import streamlit as st

from src.chatbot import FAQChatbot


# Dataset location.
DATASET_PATH = "data/faq_data_cleaned.csv"


# Configure the Streamlit page.
st.set_page_config(
    page_title="Academic FAQ Chatbot",
    page_icon="🎓",
    layout="centered"
)


# Load the chatbot only once.
@st.cache_resource
def load_chatbot():
    return FAQChatbot(DATASET_PATH)


# Application heading.
st.title("🎓 Academic FAQ Chatbot")

st.write(
    "Ask questions about academic information. "
    "Answers are generated using the provided FAQ dataset."
)


# Initialize the chatbot.
try:
    chatbot = load_chatbot()
    st.success("Chatbot is ready!")

except Exception as error:
    st.error(f"Could not initialize the chatbot: {error}")
    st.stop()


# Initialize chat history.
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages.
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Accept a new question.
question = st.chat_input("Ask your academic question...")


if question:

    # Display and save the user's question.
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate and display the chatbot's answer.
    with st.chat_message("assistant"):

        with st.spinner("Searching the FAQ dataset..."):

            try:
                result = chatbot.ask(question)

                answer = result["answer"]

                st.markdown(answer)

                # Display retrieved sources.
                if result["sources"]:

                    with st.expander("View retrieved FAQ sources"):

                        for source in result["sources"]:

                            st.markdown(
                                f"**Source:** {source['source_id']}"
                            )

                            st.markdown(
                                f"**Question:** {source['question']}"
                            )

                            st.markdown(
                                f"**Answer:** {source['answer']}"
                            )

                            st.markdown(
                                f"**Similarity:** "
                                f"{source['similarity_score']:.4f}"
                            )

                            st.markdown(
                                f"**Reranking score:** "
                                f"{source['rerank_score']:.4f}"
                            )

                            st.divider()

            except Exception as error:

                answer = (
                    "Something went wrong while generating the answer."
                )

                st.error(f"{answer}\n\nDetails: {error}")

    # Save the assistant's response.
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
