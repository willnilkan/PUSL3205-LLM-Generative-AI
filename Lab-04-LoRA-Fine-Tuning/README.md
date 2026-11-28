# Lab 04 — LoRA Fine-Tuning: Campus Essentials Support Assistant

## Laboratory Session
- **Module:** PUSL 3205 – Large Language Models and Generative AI
- **Session:** Lab 04 – Parameter-Efficient Fine-Tuning (LoRA) of `Qwen/Qwen2.5-0.5B-Instruct`
- **Artifacts:** [`fine_tune_campus_essentials_lora.ipynb`](./fine_tune_campus_essentials_lora.ipynb), [`fine_tune_campus_essentials_lora.py`](./fine_tune_campus_essentials_lora.py), [`REPORT.md`](./REPORT.md), [`requirements.txt`](./requirements.txt)

## Objective
Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` using Low-Rank Adaptation (`peft` + `trl`) so the model accurately learns domain-specific policies, pricing, and out-of-scope boundaries for **Campus Essentials** (the university campus store) and demonstrates clear quantitative improvement over the base model.

## Tasks and Implementation
1. **Notebook Refactoring & Cleanup:** Consolidated all dependencies (`transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `torchao>=0.16.0`, `sacrebleu`) into a single setup cell, removed redundant debug cells, and structured the workflow into 8 Markdown-documented stages.
2. **Dataset Expansion:** Expanded the Campus Essentials Q&A dataset from 10 to **30 diverse pairs** covering store hours, library-adjacent location, cash/card payments, 7-day damaged-item exchanges with receipt, notebooks (LKR 350), StudyPack Mini (LKR 875), 13% Wednesday notebook discount, 36-hour textbook holds, USB drives, T-shirts, and out-of-scope refusals.
3. **System Prompt & Hyperparameter Tuning:** Added a consistent store `SYSTEM_PROMPT` to `format_example()` and `generate_answer()`. Configured `LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05)` (`4,399,104` trainable params = `0.8826%`) and `SFTConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, num_train_epochs=15, learning_rate=2e-4)`.
4. **CPU/GPU Portability:** Conditioned `device_map`, `low_cpu_mem_usage`, `gradient_checkpointing`, and `dataloader_pin_memory` on `torch.cuda.is_available()`.

## Results and Evidence
- **Hardware:** NVIDIA Tesla T4 GPU (14.56 GB VRAM) in Google Colab
- **Training:** 15 epochs (**225 steps**), Final Training Loss = **`0.2855`** (vs. `4.0235` in the original 6-step baseline)
- **Quantitative (`sacrebleu`):** Base Model BLEU = **`1.93`** → Fine-Tuned Model BLEU = **`32.74`** (+30.81 points)
- **Qualitative:** Accurately recalled StudyPack Mini pricing (LKR 875), 13% Wednesday discount, and 36-hour textbook hold, with full outputs preserved in [`fine_tune_campus_essentials_lora.ipynb`](./fine_tune_campus_essentials_lora.ipynb) and [`REPORT.md`](./REPORT.md).

## Observations
- Increasing gradient updates from 6 to 225 steps and adding a consistent system prompt eliminated the severe underfitting seen in the baseline.
- Minor overfitting/hallucination remained on out-of-scope (`laptop chargers`) and combined-item queries due to the small 30-example dataset and 0.5B model size.

## Learning Outcomes
- Diagnosed and resolved LLM underfitting through dataset curation, chat-template alignment, and SFT hyperparameter tuning.
- Implemented and benchmarked LoRA adapters using `peft`, `trl`, and `sacrebleu`.

## Setup & Run

```bash
pip install -r requirements.txt
python fine_tune_campus_essentials_lora.py
```
