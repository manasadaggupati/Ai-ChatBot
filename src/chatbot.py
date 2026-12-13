
"""Connect all modules to create the complete RAG chatbot."""

from src.data_loader import load_dataset
from src.preprocessing import preprocess_dataset
from src.document_processor import prepare_documents
from src.embedding_generator import generate_embeddings
from src.vector_store import build_vector_store
from src.retriever import retrieve_documents
from src.response_generator import generate_response


class FAQChatbot:
    """Complete RAG-based Academic FAQ Chatbot."""

    def __init__(self, dataset_path):
        """Load and prepare the FAQ dataset only once."""

        print("Loading FAQ dataset...")

        # Step 1: Load dataset.
        dataframe = load_dataset(dataset_path)

        # Step 2: Clean dataset.
        cleaned_dataframe = preprocess_dataset(dataframe)

        # Step 3: Convert FAQs into searchable documents.
        documents = prepare_documents(cleaned_dataframe)

        # Step 4: Generate embeddings.
        embedding_result = generate_embeddings(documents)

        # Step 5: Build FAISS vector store.
        self.vector_store = build_vector_store(embedding_result)

        print("Chatbot initialized successfully!")

    def ask(self, question):
        """Retrieve relevant FAQs and generate an answer."""

        # Step 6: Retrieve relevant documents.
        retrieved_documents = retrieve_documents(
            question,
            self.vector_store,
            top_k=3
        )

        # Step 7: Generate grounded response.
        answer = generate_response(
            question,
            retrieved_documents
        )

        return {
            "question": question,
            "answer": answer,
            "sources": retrieved_documents
        }
