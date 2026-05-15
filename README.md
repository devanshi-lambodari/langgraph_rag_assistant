# LangGraph RAG Assistant

A self-corrective Retrieval-Augmented Generation (RAG) assistant built using LangGraph, FastAPI, ChromaDB, HuggingFace Embeddings, and Groq LLMs.

This project demonstrates a workflow-based AI architecture capable of:

* semantic document retrieval
* document relevance grading
* query rewriting
* grounded answer generation
* dynamic document ingestion

---

# Features

## Self-Corrective RAG Workflow

Implemented using LangGraph with conditional routing.

Workflow:

```text
User Query
   ↓
Retrieve Documents
   ↓
Grade Relevance
   ↓
Relevant?
 ├── YES → Generate Answer
 └── NO → Rewrite Query → Retry Retrieval
```

---

## Semantic Search

Uses HuggingFace sentence-transformer embeddings with ChromaDB vector storage for semantic document retrieval.

---

## Dynamic Document Ingestion

New `.txt` documents can be uploaded dynamically using the `/ingest` endpoint.

---

## FastAPI Backend

Interactive API documentation available through Swagger UI.

---

# Tech Stack

| Technology             | Purpose                   |
| ---------------------- | ------------------------- |
| Python                 | Core programming language |
| LangGraph              | Workflow orchestration    |
| LangChain              | RAG pipeline components   |
| ChromaDB               | Vector database           |
| HuggingFace Embeddings | Semantic embeddings       |
| Groq                   | LLM inference             |
| FastAPI                | Backend API               |
| Uvicorn                | ASGI server               |

---

# Project Structure

```text
langgraph_rag_assistant/
│
├── app/
│   ├── ingestion.py
│   ├── retriever.py
│   ├── generator.py
│   ├── graph.py
│   ├── main.py
│   └── state.py
│
├── docs/
│   ├── fastapi_intro.txt
│   ├── pydantic.txt
│   ├── routing.txt
│   └── sql_.txt
│
├── chroma_db/
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Architecture Overview

## 1. Ingestion Pipeline

Documents are:

```text
Loaded
→ Split into chunks
→ Converted into embeddings
→ Stored in ChromaDB
```

Chunking uses:

```python
chunk_size=500
chunk_overlap=100
```

---

## 2. Retrieval

User queries are embedded and matched semantically against vectorized document chunks.

---

## 3. Document Grading

Retrieved documents are evaluated by the LLM for relevance before answer generation.

---

## 4. Query Rewriting

If no relevant documents are found, the query is rewritten automatically and retrieval is retried.

---

## 5. Answer Generation

The LLM generates grounded answers using only retrieved context.

---

# API Endpoints

## Root Endpoint

```http
GET /
```

Returns API health status.

---

## Query Endpoint

```http
POST /query
```

Example Request:

```json
{
  "question": "What is Pydantic used for?"
}
```

Example Response:

```json
{
  "answer": "Pydantic is used for data validation in Python."
}
```

---

## Documents Endpoint

```http
GET /documents
```

Returns indexed documents.

---

## Feedback Endpoint

```http
POST /feedback
```

Stores user feedback.

---

## Ingest Endpoint

```http
POST /ingest
```

Uploads and ingests new documents dynamically.

---

# Installation

## Clone Repository

```bash
git clone https://github.com/devanshi-lambodari/langgraph_rag_assistant.git
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

Activate environment:

### Windows

```bash
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file in the root directory.

Example:

```env
GROQ_API_KEY=your_api_key_here
```

---

# Running the Project

## Step 1 — Run Ingestion

```bash
python app/ingestion.py
```

---

## Step 2 — Start FastAPI Server

```bash
uvicorn app.main:api --reload
```

---

## Step 3 — Open Swagger Docs

```text
http://127.0.0.1:8000/docs
```

---

# Future Improvements

* Persistent feedback storage
* Better retrieval ranking
* PDF support
* Streaming responses
* Frontend UI integration
* Hybrid retrieval
* Conversation memory
* Docker deployment

---

# Learning Outcomes

This project demonstrates:

* workflow-based AI orchestration
* retrieval engineering
* vector databases
* semantic search
* FastAPI backend development
* LangGraph state management
* self-corrective RAG pipelines

---

# Author

Devanshi Lambodari  
devanshilambodari@gmail.com
