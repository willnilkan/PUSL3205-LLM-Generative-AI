# Final Reflection — PUSL 3205: Large Language Models and Generative AI

**Author:** Nilkan Coonghe (`willnilkan`)  
**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Repository:** [PUSL3205-LLM-Generative-AI](https://github.com/willnilkan/PUSL3205-LLM-Generative-AI)

---

## 1. Progression Across Laboratories (Labs 01–06)

Across the six practical laboratories of **PUSL 3205**, I progressed from running foundational local models to designing, training, grounding, and orchestrating end-to-end generative AI systems:

1. **Local LLM Inference & Environment Setup (Lab 01):** Configured local LLM execution workflows (`Lab_01_notebook.ipynb`) and Ollama-backed inference, establishing how model quantization, context windows, and hardware constraints (CPU vs. GPU VRAM) affect latency and generation quality.
2. **Prompt Engineering & Applied Product Design (Lab 02 — *FoodLoop*):** Collaborated with an LLM to design *FoodLoop*, a student food-waste reduction platform. A key takeaway was **architectural separation of concerns**: delegating deterministic numerical forecasting to a `RandomForestRegressor`, visual logging to computer vision, and creative/linguistic tasks (leftover recipes and marketplace listings) to constrained LLM prompts.
3. **Transformer Architecture from Scratch (Lab 03 — *Tiny Transformer*):** Built an 80,843-parameter Pre-LayerNorm decoder-only Transformer in PyTorch trained on `roneneldan/TinyStories` (900 train / 100 val stories). Implementing causal multi-head self-attention, positional embeddings, AdamW with gradient clipping, and temperature + top-$k$ sampling demystified how autoregressive next-token prediction works under the hood.
4. **Parameter-Efficient Fine-Tuning with LoRA (Lab 04 — *Campus Essentials*):** Fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` using PEFT/LoRA (`r=8`, `lora_alpha=16`, `4,399,104` trainable parameters = `0.8826%`) and TRL `SFTTrainer`. Diagnosing and fixing severe underfitting (from 10 examples / 6 steps / `loss=4.0235` / `BLEU=1.12` to 30 examples / 225 steps / `loss=0.2855` / `BLEU=32.74` vs. `1.93` base on an NVIDIA Tesla T4 GPU) demonstrated how dataset coverage, consistent chat-template system prompts, and gradient update counts directly govern domain adaptation.
5. **Retrieval-Augmented Generation & Reranking (Lab 05 — *University Assistant*):** Built a Streamlit + LangChain + ChromaDB RAG pipeline using `qwen3-embedding:0.6b`, SHA-256 PDF deduplication, and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking (`k=10 → top 3`) with `llama3.2:3b` to produce source-cited answers (`[Source N]`).
6. **Tool-Using AI Agents & Workflow Orchestration (Lab 06):** Implemented both a local LangChain `@tool` desktop agent (`ChatOllama` + `pyautogui` + `pygetwindow` for Windows Calculator automation) and a multi-tool n8n University Assistant integrating Ollama, buffer memory, Google Workspace tools (Calendar, Sheets, Docs, Gmail), and an in-memory RAG vector store.

---

## 2. Key Technical Challenges Overcome

- **Diagnosing Underfitting in LoRA SFT (Lab 04):** The initial 10-example training run with `gradient_accumulation_steps=4` and `num_train_epochs=3` yielded only 6 optimizer steps, leaving the adapter identical to the base model (`BLEU=1.12`). Expanding the dataset to 30 curated Q&A pairs, enforcing a consistent `SYSTEM_PROMPT`, aligning `float16` precision on T4, and increasing updates to 225 steps reduced training loss to `0.2855` and lifted BLEU to `32.74`.
- **CPU vs. GPU Device Placement (`meta` Tensor Error):** Running `device_map="auto"` on a CPU-only machine caused `accelerate` to offload weights to the `meta` device, triggering `RuntimeError` during `loss.backward()`. Conditioning `device_map`, `low_cpu_mem_usage`, `gradient_checkpointing`, and `dataloader_pin_memory` on `torch.cuda.is_available()` resolved portability across Colab T4 and local CPU environments.
- **RAG Retrieval Precision vs. Context Noise (Lab 05):** Single-stage dense vector search often surfaces loosely related chunks. Adding a two-stage retrieval + Cross-Encoder reranking step (`k=10 → 3`) alongside strict system-prompt grounding rules prevented unsupported hallucinations and preserved page-level citations.
- **Reliable Tool Invocation (Lab 06):** Local 3B models require explicit, unambiguous tool docstrings, strict `SystemMessage` rules, and input validation (e.g., character allowlisting in `open_calculator`) to prevent unsafe execution or skipped tool calls.

---

## 3. Ethical, Safety & Deployment Insights

- **Hallucination & Small-Model Overfitting:** Even at `BLEU=32.74`, the 0.5B LoRA model exhibited minor overfitting on out-of-scope queries (e.g., `laptop chargers`) when training examples were limited to 30 pairs. Production deployments require larger negative-example sets, confidence thresholds, or RAG-backed grounding.
- **Prompt Injection & Grounding Boundaries:** In Lab 05, the RAG system prompt explicitly instructs the model to ignore instructions embedded inside retrieved PDFs and to report conflicting sources rather than fabricating consensus.
- **Privacy & Local-First Execution:** Running `llama3.2:3b` and `qwen3-embedding:0.6b` locally via Ollama keeps sensitive university documents and desktop actions on-device, while `.gitignore` hygiene ensures model weights, vector databases, and credentials are never committed to version control.
- **Human-in-the-Loop for Autonomous Actions:** Desktop GUI automation (`pyautogui`) and external API actions (sending emails via Gmail or creating Calendar events in n8n) carry real-world side effects and must be gated by input sanitization and user confirmation in production.
