# Campus Essentials Customer Support — LoRA Fine-Tuning (`Qwen2.5-0.5B-Instruct`)

This project fine-tunes **`Qwen/Qwen2.5-0.5B-Instruct`** using **LoRA** (`peft` + `trl`) on a curated 30-example Q&A dataset for **Campus Essentials** (a university campus store), turning a generic base LLM into a policy-grounded customer support assistant.

## Project Structure

- `fine_tune_campus_essentials_lora.ipynb` — Executed Google Colab notebook (NVIDIA Tesla T4 GPU) with full outputs and BLEU evaluation.
- `fine_tune_campus_essentials_lora.py` — Clean standalone Python script (CPU & CUDA compatible).
- `REPORT.md` — Detailed technical report covering root-cause diagnosis, hyperparameters, loss convergence (`0.2855`), qualitative results, and BLEU scores (`1.93` → `32.74`).
- `requirements.txt` — Python dependencies.
- `.gitignore` — Excludes model checkpoints/adapters (`uni_fundamentals_lora/`) and cache files.

## LoRA Configuration

- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Rank (`r`):** `8`
- **Alpha (`lora_alpha`):** `16`
- **Dropout:** `0.05`
- **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Trainable Parameters:** `4,399,104` / `498,431,872` (`0.8826%`)

## Setup & Run

```bash
pip install -r requirements.txt
python fine_tune_campus_essentials_lora.py
```

Or open `fine_tune_campus_essentials_lora.ipynb` in Google Colab with a **T4 GPU** runtime and run all cells.

## Inference Quick Start (`PeftModel`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_path = "./uni_fundamentals_lora/final_adapter"
system_prompt = (
    "You are a helpful customer support assistant for Campus Essentials, "
    "the university campus store. Answer concisely and accurately based on store policies."
)

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "How much is the StudyPack Mini?"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=120, do_sample=False, pad_token_id=tokenizer.pad_token_id)

answer = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
print(answer)
```

## Results Summary (Tesla T4 GPU)

- **Training:** 15 epochs (225 steps), Final Training Loss = `0.2855`
- **Corpus BLEU (`sacrebleu`):** Base Model `1.93` → Fine-Tuned Model **`32.74`**
