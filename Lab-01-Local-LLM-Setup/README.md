# Lab 01 — Local LLM Setup

## Laboratory Session
- **Module:** PUSL 3205 – Large Language Models and Generative AI
- **Session:** Lab 01 – Local LLM Setup & Inference Basics
- **Artifacts:** [`Lab_01_notebook.ipynb`](./Lab_01_notebook.ipynb)

## Objective
Set up a local Python/Jupyter environment for running open-weight Large Language Models and verify prompt-response inference workflows without relying on external proprietary APIs.

## Tasks and Implementation
1. Configured the Jupyter notebook environment (`Lab_01_notebook.ipynb`) and verified core Python dependencies.
2. Loaded local/open-weight LLM inference pipelines and tested basic prompt completion and parameter behavior.
3. Validated reproducible execution and output formatting inside the notebook.

## Results and Evidence
- Working, executed notebook preserved in [`Lab_01_notebook.ipynb`](./Lab_01_notebook.ipynb) demonstrating successful environment initialization and local model inference outputs.

## Observations
- Local inference latency and memory usage depend heavily on model parameter size, precision/quantization, and whether execution runs on CPU or GPU.
- Establishing a clean local environment early simplifies debugging in later fine-tuning, RAG, and agent laboratories.

## Learning Outcomes
- Configured and verified a local LLM development environment.
- Understood foundational trade-offs between model size, hardware resources, and inference speed.
