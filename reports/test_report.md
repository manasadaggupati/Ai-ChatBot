\# Academic FAQ Chatbot – Test Report



\## 1. Project Overview



The Academic FAQ Chatbot is a Retrieval-Augmented Generation (RAG) application that answers academic questions using a provided FAQ dataset.



The application uses:

\- Python

\- Pandas

\- Sentence Transformers

\- FAISS

\- Cross-Encoder

\- Groq LLM API

\- Streamlit



\## 2. Testing Objectives



\- Verify that relevant FAQ documents are retrieved.

\- Verify that Cross-Encoder reranking improves document ordering.

\- Verify that generated answers are supported by retrieved documents.

\- Verify that unsupported questions return the predefined fallback.

\- Check that the application handles different question formats.



\## 3. Test Cases



| ID | Test Question | Expected Result | Actual Result | Status |

|---|---|---|---|---|

| TC01 | What are the eligibility requirements for admission? | Program-specific admission requirements | Correct answer retrieved using faq\_226 | PASS |

| TC02 | How do I transfer to Saint Mary's University? | Transfer-credit procedure | Correct answer retrieved using faq\_071 | PASS |

| TC03 | When can I apply at SMU? | Application timing information | Correct answer retrieved using faq\_072 | PASS |

| TC04 | Who is eligible for EPass? | EPass eligibility criteria | Correct answer retrieved using faq\_085 | PASS |

| TC05 | What documents are required for admission? | Required admission documents | Relevant admission information retrieved | PASS |

| TC06 | What is the application fee? | Application fee amount | Correct answer: $50 | PASS |

| TC07 | How do I apply for a Student Loan? | Student loan application procedure | Correct answer retrieved using faq\_024 | PASS |

| TC08 | How do I apply for SMU residence? | Residence application information | Relevant information retrieved, but the source contains outdated 2024–25 dates | PASS WITH LIMITATION |

| TC09 | What is the weather on Mars? | Predefined fallback response | Expected fallback returned | PASS |

| TC10 | Who won FIFA World Cup in 2022? | Predefined fallback response | Expected fallback returned | PASS |



\## 4. Retrieval and Reranking Validation



The following source-ranking results were manually verified during application testing.



| Query | Top Retrieved Source | Similarity Score | Reranking Score |

|---|---|---:|---:|

| Admission eligibility | faq\_226 | 0.4435 | 1.0462 |

| Transfer to SMU | faq\_071 | 0.7787 | 9.0000 |

| Application timing | faq\_072 | 0.7577 | 8.1686 |

| EPass eligibility | faq\_085 | 0.7073 | 9.0709 |



The Cross-Encoder reranks candidate documents according to their relevance to the user's query.



Note: Similarity and reranking scores are model-specific relevance signals, not probabilities or direct measures of answer accuracy.



\## 5. Unsupported Question Handling



The chatbot was tested with questions outside the provided dataset.



Expected fallback:



"I could not find this information in the provided dataset."



The chatbot returned the expected fallback for:

\- What is the weather on Mars?

\- Who won FIFA World Cup in 2022?



\## 6. Testing Summary



A total of 10 unique questions were manually tested.



\- 7 questions returned relevant academic information without a recorded limitation.

\- 1 question returned relevant information with outdated dates.

\- 2 unsupported questions returned the predefined fallback response.

\- Retrieval and Cross-Encoder reranking were manually examined for selected queries.



These results demonstrate the core functionality of the RAG chatbot. However, they do not establish complete retrieval accuracy or guarantee that every generated answer is fully grounded.



\## 7. Known Limitations



\- Retrieval quality depends on the embedding and reranking models.

\- Similarity and reranking thresholds require further calibration.

\- Some FAQ records contain outdated information.

\- The LLM may generate unsupported details if retrieval and grounding checks are insufficient.

\- The chatbot is limited to information available in the dataset.



\## 8. Conclusion



The Academic FAQ Chatbot successfully demonstrated its core RAG workflow: document processing, embedding generation, FAISS-based retrieval, Cross-Encoder reranking, and LLM-based response generation.



The application also demonstrated fallback handling for unsupported questions.



Manual testing confirmed the main

