# PUSL 3205 – Large Language Models and Generative AI

A portfolio monorepo containing all six practical laboratories for **PUSL 3205 – Large Language Models and Generative AI**, progressing from local LLM setup and prompt engineering to building a character-level Transformer from scratch, LoRA fine-tuning, RAG with cross-encoder reranking, and tool-using AI agents.

> 📄 **Portfolio Reflection:** Read the module-wide synthesis, technical challenges, and ethical/deployment insights in **[`Final-Reflection.md`](./Final-Reflection.md)**.

## Labs Overview

| Lab | Folder | Focus | Key Technologies |
| :---: | :--- | :--- | :--- |
| **01** | [`Lab-01-Local-LLM-Setup`](./Lab-01-Local-LLM-Setup) | Local LLM environment & inference basics | Python, Jupyter, Hugging Face / Ollama |
| **02** | [`Lab-02-Prompt-Engineering`](./Lab-02-Prompt-Engineering) | LLM applications in everyday life (*FoodLoop* group project) | Prompt Engineering, System Design |
| **03** | [`Lab-03-Tiny-Transformer`](./Lab-03-Tiny-Transformer) | Autoregressive character-level Transformer from scratch (TinyStories) | PyTorch, Pre-LN Causal MHA, Top-$k$ Sampling |
| **04** | [`Lab-04-LoRA-Fine-Tuning`](./Lab-04-LoRA-Fine-Tuning) | LoRA SFT of `Qwen2.5-0.5B-Instruct` for *Campus Essentials* | Transformers, PEFT/LoRA (`r=8, α=16`), TRL, `sacrebleu` |
| **05** | [`Lab-05-RAG-University-Assistant`](./Lab-05-RAG-University-Assistant) | Document-grounded University AI Assistant with reranking | LangChain, ChromaDB, Ollama, CrossEncoder, Streamlit |
| **06** | [`Lab-06-Tool-Using-AI-Agent`](./Lab-06-Tool-Using-AI-Agent) | Desktop tool-calling agent & multi-tool n8n assistant | LangChain Tools, Ollama, PyAutoGUI, n8n |

## Tech Stack

- **Core ML & Fine-Tuning:** PyTorch, Hugging Face `transformers`, `datasets`, `peft` (LoRA), `trl` (`SFTTrainer`), `sacrebleu`
- **RAG & Vector Search:** LangChain, ChromaDB, PyMuPDF, `sentence-transformers` (`ms-marco-MiniLM-L-6-v2`)
- **Local Inference & Automation:** Ollama (`llama3.2:3b`, `qwen3-embedding:0.6b`), Streamlit, n8n, PyAutoGUI

## Highlights

- **Lab 03 (Tiny Transformer):** Built an 80,843-parameter Pre-LN Decoder-Only Transformer from scratch in PyTorch and ran controlled ablations across layers, attention heads, and training steps.
- **Lab 04 (Campus Essentials LoRA):** Resolved severe underfitting (`loss = 4.0235`, `BLEU = 1.12`) by expanding the Q&A dataset to 30 examples, adding a consistent system prompt, and training for 15 epochs (225 steps) on an NVIDIA Tesla T4 GPU—achieving **`0.2855` final training loss** and lifting **`sacrebleu` corpus BLEU from `1.93` to `32.74`**.
- **Lab 05 (University RAG):** Implemented SHA-256 deduplicated PDF ingestion into ChromaDB paired with Cross-Encoder reranking (`k=10 → top 3`) and source-cited Streamlit chat responses.
- **Lab 06 (Tool-Using Agent):** Combined local `ChatOllama` tool-calling (`open_calculator` desktop automation) with an n8n multi-tool University Assistant integrating Google Calendar, Sheets, Docs, Gmail, and RAG.
