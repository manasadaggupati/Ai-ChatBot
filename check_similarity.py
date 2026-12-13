
import pandas as pd

from src.document_processor import prepare_documents
from src.embedding_generator import generate_embeddings
from src.vector_store import build_vector_store
from src.retriever import retrieve_documents


# Load the cleaned FAQ dataset.
df = pd.read_csv("data/faq_data_cleaned.csv")

# Prepare FAQ documents.
documents = prepare_documents(df)

# Generate embeddings.
embedding_result = generate_embeddings(documents)

# Build FAISS vector store.
vector_store = build_vector_store(embedding_result)

# Test 1: A question that exists in the dataset.
valid_query = str(df.iloc[0]["question"])

# Test 2: An unrelated question.
invalid_query = "What is the weather like on Mars today?"

# Retrieve matching documents.
valid_results = retrieve_documents(valid_query, vector_store)
invalid_results = retrieve_documents(invalid_query, vector_store)


print("\n========== VALID QUESTION ==========")
print("Question:", valid_query)

for result in valid_results:
    print("Similarity:", result["similarity_score"])
    print("FAQ:", result["question"])


print("\n========== UNRELATED QUESTION ==========")
print("Question:", invalid_query)

for result in invalid_results:
    print("Similarity:", result["similarity_score"])
    print("FAQ:", result["question"])
