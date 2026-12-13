# Academic FAQ Chatbot – RAG-Based Question Answering System

## 1. Project Overview

The Academic FAQ Chatbot is a Retrieval-Augmented Generation (RAG) application that answers academic questions using a provided FAQ dataset.

Instead of relying entirely on an LLM's pretrained knowledge, the chatbot retrieves relevant information from the dataset and uses it as context to generate answers.

If the requested information is not available in the dataset, the chatbot returns a predefined fallback response.

## 2. Features

- Load FAQ data from CSV and JSON files.
- Preprocess and clean FAQ records.
- Convert FAQ records into structured documents.
- Generate semantic embeddings using Sentence Transformers.
- Store and search document embeddings using FAISS.
- Rerank retrieved documents using a Cross-Encoder.
- Generate context-based answers using the Groq API.
- Reject unsupported questions using retrieval thresholds.
- Provide an interactive chat interface using Streamlit.
- Display retrieved FAQ sources and relevance scores.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset loading and preprocessing |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector similarity search |
| Cross-Encoder | Retrieved document reranking |
| Groq API | LLM-based response generation |
| Streamlit | Chat interface |
| Pytest | Automated testing |

### Models Used

- Embedding model: `all-MiniLM-L6-v2`
- Reranking model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- LLM: `openai/gpt-oss-120b` through Groq

## 4. Project Architecture

The application follows this RAG pipeline:

1. **Data Loading:** Reads FAQ records from CSV or JSON files.
2. **Preprocessing:** Cleans text and removes invalid or duplicate records.
3. **Document Processing:** Converts FAQ records into structured documents.
4. **Embedding Generation:** Generates vector representations using Sentence Transformers.
5. **Vector Storage:** Stores normalized embeddings in a FAISS index.
6. **Retrieval:** Retrieves candidate FAQ documents based on semantic similarity.
7. **Reranking:** Uses a Cross-Encoder to rank candidate documents by relevance.
8. **Response Generation:** Sends relevant context and the user's question to the Groq LLM.
9. **User Interface:** Displays generated answers and retrieved sources through Streamlit.

## 5. Project Structure

```text
Ai-Chat-Bot/
├── data/
│   └── faq_data_cleaned.csv
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── document_processor.py
│   ├── embedding_generator.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── response_generator.py
│   └── chatbot.py
├── tests/
├── reports/
│   └── test_report.md
├── screenshots/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- A Groq API key

### Step 1: Clone the Repository

```bash
git clone https://github.com/manasadaggupati/Ai-ChatBot.git
cd Ai-ChatBot
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Add your Groq API key and model:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Replace the placeholder with your own API key.

**Important:** Never upload your `.env` file or API key to GitHub.

## 7. Running the Application

From the project root, execute:

```bash
python -m streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 8. Running Tests

To execute the complete automated test suite:

```bash
python -m pytest tests/ -v
```

## 9. Test Report and Screenshots

The project includes a manual test report covering:

- Supported academic questions.
- Paraphrased questions.
- Unsupported questions and fallback handling.
- Retrieval and reranking results.
- Known limitations.

Refer to:

- `reports/test_report.md`
- `screenshots/`

## 10. Known Limitations

- Retrieval quality depends on the embedding and reranking models.
- Similarity and reranking thresholds require further calibration.
- Some FAQ records contain outdated information.
- The LLM may generate unsupported details if retrieval and grounding checks are insufficient.
- The chatbot is limited to information available in the provided dataset.

## 11. Conclusion

The Academic FAQ Chatbot demonstrates the core RAG workflow, including document processing, embedding generation, FAISS-based retrieval, Cross-Encoder reranking, and LLM-based response generation.

It also demonstrates fallback handling for unsupported questions through an interactive Streamlit application.