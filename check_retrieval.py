
from src.chatbot import FAQChatbot
from src.retriever import _get_embedding_model, _get_reranker
from src.vector_store import search_similar_documents


bot = FAQChatbot("data/faq_data_cleaned.csv")

model = _get_embedding_model()
reranker = _get_reranker()

queries = [
    "What documents are required for admission?",
    "What is the application fee?"
]

for query in queries:

    print("\n" + "=" * 60)
    print("QUERY:", query)
    print("=" * 60)

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    results = search_similar_documents(
        bot.vector_store["index"],
        bot.vector_store["documents"],
        query_embedding,
        top_k=10
    )

    target = [
        doc for doc in results
        if doc["question"].strip().lower() == "how to transfer to smu?"
    ]

    if target:
        document = target[0]

        score = reranker.predict([
            [query, document["document_text"]]
        ])[0]

        print("FAQ FOUND:", document["question"])
        print("Similarity score:", round(document["similarity_score"], 4))
        print("Reranking score:", round(float(score), 4))

    else:
        print("Target FAQ not found.")
