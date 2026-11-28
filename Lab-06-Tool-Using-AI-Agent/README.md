# Lab 06 — Tool-Using AI Agent & n8n University Assistant

## Laboratory Session
- **Module:** PUSL 3205 – Large Language Models and Generative AI
- **Session:** Lab 06 – Tool-Calling AI Agents & Workflow Automation
- **Artifacts:** [`agent.py`](./agent.py), [`university_assistant_workflow.json`](./university_assistant_workflow.json), [`PUSL3205_Lab6_Report_Nilkan_Coonghe.docx`](./PUSL3205_Lab6_Report_Nilkan_Coonghe.docx), [`requirements.txt`](./requirements.txt)

## Objective
Design and implement tool-using AI agents that bridge local LLM reasoning with deterministic external actions—both via Python/LangChain desktop automation and a multi-tool n8n workflow.

## Tasks and Implementation
1. **Desktop Tool-Calling Agent (`agent.py`):**
   - Initialized `ChatOllama(model="llama3.2:3b", temperature=0)` and bound a custom `@tool open_calculator(expression: str)` using `llm.bind_tools([open_calculator])`.
   - Validated mathematical expressions against a safe character allowlist (`0123456789+-*/(). `), launched `calc.exe` via `subprocess.Popen`, focused the window with `pygetwindow`, and automated input via `pyautogui`.
   - Implemented a `SystemMessage` / `HumanMessage` / `ToolMessage` agent loop.
2. **n8n Multi-Tool University Assistant (`university_assistant_workflow.json`):**
   - Built an n8n LangChain AI Agent workflow (`@n8n/n8n-nodes-langchain.chatTrigger` → `agent`) backed by `llama3.2:3b` (Ollama), `Simple Memory` (`contextWindowLength: 10`), **Google Calendar** (Get/Create Events in `Asia/Colombo`), **Google Sheets**, **Google Docs**, **Gmail**, and an in-memory **University Knowledge Base (RAG)** using `qwen3-embedding:0.6b`.
3. **Documentation:** Compiled full practical analysis and testing in `PUSL3205_Lab6_Report_Nilkan_Coonghe.docx`.

## Results and Evidence
- Verified Python tool-calling loop in [`agent.py`](./agent.py) (`ast.parse` syntax-validated) and clean, credential-free n8n workflow export in [`university_assistant_workflow.json`](./university_assistant_workflow.json), alongside the full Lab 6 report.

## Observations
- Small local models (`llama3.2:3b`) rely heavily on explicit `SystemMessage` directives and clear `@tool` docstrings to invoke tools reliably instead of answering arithmetic directly.
- Desktop GUI automation requires window-focus timing guards and strict input allowlisting to avoid unintended keystrokes.

## Learning Outcomes
- Implemented LangChain tool binding and iterative `ToolMessage` execution loops with local Ollama models.
- Orchestrated multi-tool agent workflows in n8n combining conversational memory, productivity APIs, and RAG.

## Setup & Run (`agent.py`)

```bash
ollama pull llama3.2:3b
pip install -r requirements.txt
python agent.py
```
