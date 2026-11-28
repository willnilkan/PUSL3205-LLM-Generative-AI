# Lab 05 — RAG University Assistant

## Laboratory Session
- **Module:** PUSL 3205 – Large Language Models and Generative AI
- **Session:** Lab 05 – Retrieval-Augmented Generation (RAG) with Cross-Encoder Reranking
- **Artifacts:** [`app.py`](./app.py), [`ingest.py`](./ingest.py), [`rag_pipeline.py`](./rag_pipeline.py), [`requirements.txt`](./requirements.txt)

## Objective
Build a local, document-grounded University AI Assistant capable of ingesting university PDF documents, retrieving relevant passages via semantic vector search, reranking results for precision, and generating cited answers without fabricating unsupported facts.

## Tasks and Implementation
1. **PDF Ingestion (`ingest.py`):** Validated uploaded `%PDF-` files, deduplicated via SHA-256 `file_hash`, extracted pages with `PyMuPDFLoader`, chunked text with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`, embedded with `OllamaEmbeddings(model="qwen3-embedding:0.6b")`, and persisted vectors in `Chroma` (`chroma_db/`).
2. **Two-Stage Retrieval & Reranking (`rag_pipeline.py`):** Retrieved `k=10` candidate chunks via `vectorstore.similarity_search`, reranked them using `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`, and retained the top 3 chunks.
3. **Grounded Generation & UI (`app.py`):** Invoked `ChatOllama(model="llama3.2:3b", temperature=0)` with strict system-prompt grounding rules (`[Source N]` citations, prompt-injection resistance, conflict reporting) inside a Streamlit chat interface.

## Results and Evidence
- Working multi-module Streamlit RAG application (`app.py`, `ingest.py`, `rag_pipeline.py`) supporting multi-PDF upload, duplicate detection, and expandable `[Source N]` page-level citations.

## Observations
- Two-stage retrieval (bi-encoder vector search followed by cross-encoder reranking) noticeably improves top-3 context relevance compared to raw cosine similarity alone.
- Content-hash deduplication prevents redundant chunk indexing when the same PDF is uploaded multiple times.

## Learning Outcomes
- Built an end-to-end local RAG pipeline combining ChromaDB, Ollama embeddings/LLMs, and Cross-Encoder reranking.
- Implemented prompt-injection safeguards and verifiable source attribution in a Streamlit web UI.

## Setup & Run

```bash
ollama pull qwen3-embedding:0.6b
ollama pull llama3.2:3b
pip install -r requirements.txt
streamlit run app.py
```
