\# Academic FAQ Chatbot – RAG-Based Question Answering System



\## 1. Project Overview



The Academic FAQ Chatbot is a Retrieval-Augmented Generation (RAG) application that answers academic questions using a provided FAQ dataset.



Instead of relying entirely on an LLM's pretrained knowledge, the chatbot retrieves relevant information from the dataset and uses it as context to generate answers.



If the requested information is not available in the dataset, the chatbot returns a predefined fallback response.



\## 2. Features



\- Load FAQ data from CSV and JSON files.

\- Preprocess and clean FAQ records.

\- Convert FAQ records into structured documents.

\- Generate semantic embeddings using Sentence Transformers.

\- Store and search document embeddings using FAISS.

\- Rerank retrieved documents using a Cross-Encoder.

\- Generate context-based answers using the Groq API.

\- Reject unsupported questions using retrieval thresholds.

\- Provide an interactive chat interface using Streamlit.

\- Display retrieved FAQ sources and relevance scores.



\## 3. Technology Stack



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



\### Models Used



\- Embedding model: `all-MiniLM-L6-v2`

\- Reranking model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

\- LLM: `openai/gpt-oss-120b` through Groq



\## 4. Project Architecture



The application follows this RAG pipeline:



1\. \*\*Data Loading:\*\* Reads FAQ records from CSV or JSON files.

2\. \*\*Preprocessing:\*\* Cleans text and removes invalid or duplicate records.

3\. \*\*Document Processing:\*\* Converts FAQ records into structured documents.

4\. \*\*Embedding Generation:\*\* Generates vector representations using Sentence Transformers.

5\. \*\*Vector Storage:\*\* Stores normalized embeddings in a FAISS index.

6\. \*\*Retrieval:\*\* Retrieves candidate FAQ documents based on semantic similarity.

7\. \*\*Reranking:\*\* Uses a Cross-Encoder to rank candidate documents by relevance.

8\. \*\*Response Generation:\*\* Sends relevant context and the user's question to the Groq LLM.

9\. \*\*User Interface:\*\* Displays generated answers and retrieved sources through Streamlit.



\## 5. Project Structure



```text

Ai-Chat-Bot/

│

├── data/

│   └── faq\_data\_cleaned.csv

│

├── src/

│   ├── data\_loader.py

│   ├── preprocessing.py

│   ├── document\_processor.py

│   ├── embedding\_generator.py

│   ├── vector\_store.py

│   ├── retriever.py

│   ├── response\_generator.py

│   └── chatbot.py

│

├── tests/

│   ├── test\_data\_loader.py

│   ├── test\_preprocessing.py

│   ├── test\_document\_processor.py

│   ├── test\_embedding\_generator.py

│   ├── test\_vector\_store.py

│   ├── test\_retriever.py

│   ├── test\_response\_generator.py

│   └── test\_chatbot.py

│

├── reports/

│   └── test\_report.md

│

├── app.py

├── requirements.txt

├── .env.example

└── .gitignore

```



\## 6. Installation and Setup



\### Prerequisites



\- Python 3.10 or later

\- pip

\- Groq API key



\### Step 1: Clone the Repository



```bash

git clone https://github.com/manasadaggupati/Ai-ChatBot.git

cd Ai-Chat-Bot

```



\### Step 2: Create a Virtual Environment



```bash

python -m venv .venv

```



\### Step 3: Activate the Environment



Windows PowerShell:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### Step 4: Install Dependencies



```bash

pip install -r requirements.txt

```



\### Step 5: Configure Environment Variables



Create a `.env` file in the project root:



```env

GROQ\_API\_KEY=your\_groq\_api\_key

GROQ\_MODEL=openai/gpt-oss-120b

```



Replace `your\_groq\_api\_key` with your own Groq API key.



\*\*Never upload the `.env` file or expose your API key publicly.\*\*



\## 7. Running the Application



From the project root, run:



```bash

python -m streamlit run app.py

```



The application will open in your default browser.



Enter an academic question in the chat input to receive an answer based on the FAQ dataset.



\## 8. Running Tests



Execute the automated test suite using:



```bash

python -m pytest tests/ -v

```



The test suite checks individual modules and their expected behavior.



\## 9. Unsupported Question Handling



When the retriever cannot identify sufficiently relevant information, the chatbot returns:



> I could not find this information in the provided dataset.



This mechanism helps reduce unsupported answers.



\## 10. Dataset



The application currently uses a CSV dataset containing 250 academic FAQ records with two main columns:



\- `question`

\- `answer`



The dataset contains information related to Saint Mary's University.



The chatbot's answers are limited to the information available in the supplied dataset.



\## 11. Limitations



\- The chatbot can only answer questions covered by the available dataset.

\- Retrieval quality depends on embedding and reranking performance.

\- Similarity and reranking thresholds require further evaluation.

\- Some dataset information may be outdated.

\- LLM-generated answers still require validation against retrieved sources.



\## 12. Future Enhancements



\- Support additional document formats such as PDF and DOCX.

\- Add conversation memory.

\- Improve retrieval using hybrid search.

\- Add metadata-based filtering.

\- Introduce more comprehensive retrieval evaluation metrics.

\- Support multiple academic datasets.



\## 13. Conclusion



This project demonstrates an end-to-end Retrieval-Augmented Generation pipeline integrating semantic search, vector databases, document reranking, and LLM-based response generation.



It provides a practical approach to building a domain-specific FAQ chatbot with source-aware answers and unsupported-question handling.

