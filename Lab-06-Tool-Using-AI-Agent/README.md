# Lab 06 — Tool-Using AI Agent & n8n University Assistant

This lab explores tool-calling AI agents across two implementations:

1. **Desktop Tool-Using Agent (`agent.py`):** A local `ChatOllama` (`llama3.2:3b`) agent using LangChain `@tool` bindings (`open_calculator`) with `pyautogui` and `pygetwindow` to automate Windows Calculator for mathematical expressions.
2. **n8n Intelligent University Assistant (`university_assistant_workflow.json`):** A multi-tool n8n LangChain AI Agent workflow integrating `llama3.2:3b` (Ollama), `Simple Memory`, **Google Calendar** (Get/Create Events), **Google Sheets**, **Google Docs**, **Gmail**, and an in-memory **University Knowledge Base (RAG)** powered by `qwen3-embedding:0.6b`.
3. **Lab Report (`PUSL3205_Lab6_Report_Nilkan_Coonghe.docx`):** Full practical documentation and evaluation.

## Setup & Run (`agent.py`)

```bash
ollama pull llama3.2:3b
pip install -r requirements.txt
python agent.py
```

## Importing the n8n Workflow

1. Open n8n (local Docker or desktop) and import `university_assistant_workflow.json`.
2. Configure your local Ollama credential (`http://host.docker.internal:11434`) and Google Workspace OAuth credentials for Calendar, Sheets, Docs, and Gmail.
