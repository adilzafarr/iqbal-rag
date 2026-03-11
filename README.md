# Iqbal-RAG

**Retrieval-Augmented Generation over the Works of Allama Iqbal**

Iqbal-RAG is a **Retrieval-Augmented Generation (RAG) pipeline** built on the corpus of **poetic works of Allama Iqbal** in Persian and Urdu with English translation. The system enables semantic search and question answering across Iqbal's philosophical and poetic works using a **hybrid retrieval architecture** combining dense vector search and BM25 keyword retrieval.

The pipeline retrieves relevant passages from the corpus, reranks them using **Cohere's reranking models**, and supplies the most relevant context to a language model to generate responses. An interactive **Streamlit UI** allows users to explore Iqbal's writings through natural language queries.

---

## Features

- Corpus built from **11 books by Allama Iqbal**
- **Hybrid retrieval**
  - Dense vector embeddings
  - BM25 keyword search
- **Cohere reranking** for improved relevance
- **Streamlit UI** for interactive exploration
- **Structured JSON logging** for observability and debugging
- Modular pipeline design for experimentation and research

---

## System Architecture

The system follows a modern **Hybrid RAG architecture**:

```
User Query
    │
    ▼
Hybrid Retrieval
(Dense Vector Search + BM25)
    │
    ▼
Candidate Passages
    │
    ▼
Cohere Reranking
    │
    ▼
Top Ranked Context
    │
    ▼
LLM Response Generation
    │
    ▼
Answer returned in Streamlit UI
```

This approach improves retrieval quality by combining **semantic similarity** with **keyword-based search**, followed by **reranking for contextual relevance**.

---

## UI Preview

### Retrieval & Context Display

![alt text](ss/ss1.png)


![alt text](ss/ss1.png)

---

## Logging & Observability

The pipeline implements **structured JSON logging** to make debugging and monitoring easier.

Logged components include:

- `timestamp` — UTC ISO timestamp of the query
- `query` — raw user input
- `retrieved` — candidate chunks from hybrid retrieval (vector + BM25), with scores
- `reranked` — Cohere reranked results with relevance scores and final rank
- `llm_response` — final generated answer

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Vector Database | Qdrant |
| Keyword Retrieval | BM25 |
| Semantic Retrieval | Vector Embeddings |
| Reranking | Cohere Rerank API |
| Observability | Structured JSON Logging (`logs/rag_queries.log`) |

---

## Repository Structure

```
rag/
│
├── iqbal-demystified-dataset-master/   # Source corpus (11 books by Allama Iqbal)
├── json/                               # Processed JSON chunks
├── csv_output/                         # CSV exports of corpus data
│
├── llm/                                # LLM interaction layer
│   ├── rag.py                          # Core RAG pipeline
│   ├── reranking.py                    # Cohere reranking logic
│   ├── respond.py                      # Response generation
│   └── sys_prompts/                    # System prompt templates
│
├── utils/                              # Utility modules
│   ├── input_handler.py                # Query preprocessing
│   └── logger.py                       # Structured JSON logger
│
├── test/                               # Test suite
│   ├── test_retrieval.py               # Retrieval tests
│   └── test_prompt.py                  # Prompt tests
│
├── notebooks/                          # Experimentation notebooks
│   ├── chunking2.ipynb                 # Chunking strategy experiments
│   ├── datacleaning.ipynb              # Corpus cleaning
│   └── embedding.ipynb                 # Embedding generation
│
├── logs/
│   └── rag_queries.log                 # Structured JSON query logs
│
├── ss/                                 # Screenshots / UI assets
├── main.py                             # App entrypoint
└── requirements.txt
```

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export COHERE_API_KEY=your_api_key
```

### 3. Run the app

```bash
python main.py
```

---

## Example Queries

- *What is Iqbal's concept of Khudi?*
- *How does Iqbal describe the ideal Muslim?*
- *What themes appear in Asrar-e-Khudi?*
- *What does Iqbal say about self-realization?*

---

## Future Improvements

- Multilingual query support (Urdu / Persian / English)
- Better chunking strategies
- Citation highlighting in responses
- Evaluation metrics for retrieval quality
- Deployment as a public web app

---
