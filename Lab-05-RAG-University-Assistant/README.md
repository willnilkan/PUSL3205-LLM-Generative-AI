# Lab 05 — RAG University Assistant

A Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **LangChain**, **ChromaDB**, **Ollama**, and a **Cross-Encoder Reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) for answering questions grounded in university PDF documents.

## Architecture

1. **PDF Ingestion (`ingest.py`):** Validates uploaded PDFs, deduplicates via SHA-256 content hashes, extracts text with `PyMuPDFLoader`, splits into 1,000-character chunks (150 overlap), embeds with `qwen3-embedding:0.6b` (Ollama), and persists to ChromaDB (`chroma_db/`).
2. **Retrieval & Reranking (`rag_pipeline.py`):** Retrieves top-10 candidate chunks from ChromaDB, reranks them using `cross-encoder/ms-marco-MiniLM-L-6-v2`, selects the top 3 chunks, and generates grounded answers with citations (`[Source N]`) using `llama3.2:3b` via `ChatOllama`.
3. **UI (`app.py`):** Streamlit chat interface with sidebar PDF upload, stored document listing, and expandable source citations.

## Setup & Run

```bash
# Ensure Ollama is running with required models:
ollama pull qwen3-embedding:0.6b
ollama pull llama3.2:3b

pip install -r requirements.txt
streamlit run app.py
```
