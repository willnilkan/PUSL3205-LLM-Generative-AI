# Lab 03 — Developing a Tiny Transformer Language Model

## Laboratory Session
- **Module:** PUSL 3205 – Large Language Models and Generative AI
- **Session:** Lab 03 – Building a Character-Level Decoder-Only Transformer from Scratch
- **Artifacts:** [`tiny_transformer_lab.py`](./tiny_transformer_lab.py), [`tiny_transformer_lab.ipynb`](./tiny_transformer_lab.ipynb), [`create_notebook.py`](./create_notebook.py), [`REPORT.md`](./REPORT.md), [`requirements.txt`](./requirements.txt)

## Objective
Build, train, evaluate, and ablate an autoregressive character-level Transformer language model entirely from scratch in PyTorch on the `roneneldan/TinyStories` dataset.

## Tasks and Implementation
1. **Dataset Preparation:** Loaded 1,000 stories from `roneneldan/TinyStories` and split into 900 training stories (844,154 characters) and 100 validation stories (98,484 characters) with a 75-character vocabulary.
2. **Transformer Architecture:** Implemented token embeddings, learned positional embeddings (`block_size=64`, `d_model=64`), 2 Pre-LayerNorm decoder blocks with causal multi-head self-attention, MLP feed-forward layers, residual connections, and a linear `lm_head` (**80,843 trainable parameters**).
3. **Training & Decoding:** Trained with AdamW and gradient clipping using next-token cross-entropy loss, and implemented autoregressive decoding with temperature scaling and top-$k$ sampling.
4. **Controlled Ablation:** Systematically varied Transformer layer count, attention head count, and training duration to measure effects on convergence and perplexity.

## Results and Evidence
- Full quantitative metrics, parameter breakdown, loss trajectories, ablation tables, and sample generations are documented in [`REPORT.md`](./REPORT.md) and [`tiny_transformer_lab.ipynb`](./tiny_transformer_lab.ipynb).

## Observations
- Pre-LayerNorm stabilization and causal masking enable smooth convergence even on a miniature 80.8K-parameter model.
- Because the 75-character vocabulary and TinyStories syntax are constrained, the model captures lexical and syntactic patterns well, while ablations highlight the trade-off between depth/capacity and training budget.

## Learning Outcomes
- Implemented causal self-attention, Pre-LN Transformer blocks, and autoregressive decoding from scratch in PyTorch.
- Analyzed training dynamics, perplexity, and hyperparameter sensitivity through controlled empirical ablations.
