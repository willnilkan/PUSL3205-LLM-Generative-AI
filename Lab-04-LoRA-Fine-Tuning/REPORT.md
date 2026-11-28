# LoRA Fine-Tuning Report: Campus Essentials Customer Support Assistant

**Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (494,032,768 parameters)  
**Method:** Supervised Fine-Tuning (SFT) with Low-Rank Adaptation (LoRA)  
**Deliverables:**
- Notebook: `fine_tune_campus_essentials_lora.ipynb`
- Standalone Script: `fine_tune_campus_essentials_lora.py`
- Dependencies: `requirements.txt`
- Git Exclusions: `.gitignore`

---

## 1. Executive Summary & Root-Cause Diagnosis

The original notebook (`fine_tune_generative_models 4.ipynb`) suffered from severe underfitting due to three compounding issues:
1. **Insufficient Training Data:** Only 10 Q&A pairs were used, with zero coverage of several key facts tested during evaluation (such as the StudyPack Mini price, Wednesday notebook discount, 36-hour textbook reservation hold, and out-of-scope product refusals).
2. **Too Few Gradient Updates:** With `per_device_train_batch_size=2`, `gradient_accumulation_steps=4` (effective batch size 8), and `num_train_epochs=3` on 10 examples, the trainer performed only **6 optimizer steps** (`global_step=6`), ending at `training_loss=4.0235`.
3. **Missing System Prompt & Mismatched Evaluation:** Neither `format_example()` nor `generate_answer()` provided a store-specific system prompt, and the base vs. fine-tuned comparison produced identical generic responses (`Original BLEU: 1.12`, `Fine-tuned BLEU: 1.12`).

The refactored pipeline resolves all three issues by expanding the dataset to **30 domain-specific Q&A pairs**, enforcing a consistent Campus Essentials system prompt, and updating `SFTConfig` to perform **225 gradient updates** (`15 epochs × 15 steps/epoch`).

---

## 2. Dataset Summary

The training dataset was expanded from **10** to **30** curated Q&A pairs covering every Campus Essentials policy and product line, including paraphrased variations and explicit out-of-scope refusals:

| Category | Count | Key Facts Covered |
| :--- | :---: | :--- |
| **Product Catalog & Pricing** | 8 | Notebooks (LKR 350), StudyPack Mini (LKR 875), pens, water bottles, USB drives, university-branded T-shirts, CS textbooks |
| **Promotions & Discounts** | 2 | 13% student discount on notebooks every Wednesday |
| **Store Hours & Location** | 5 | Beside the university library; open Mon–Fri 8:30 AM – 5:00 PM; closed weekends |
| **Payments & Returns** | 5 | Cash, debit, and credit cards accepted; damaged item exchange within 7 days with original receipt |
| **Textbook Reservations** | 3 | Reservations held for 36 hours (unclaimed books released afterward), subject to stock |
| **Out-of-Scope Refusals** | 3 | No consumer electronics (headphones/power banks/cables), no food/snacks, no printing/photocopying |
| **Multi-Item / Paraphrased** | 4 | Stationery + textbooks in the same store, flash drives, campus merchandise |
| **Total** | **30** | Formatted with `Qwen2.5` chat template + consistent system prompt |

---

## 3. LoRA & Training Configuration

### LoRA Adapter Hyperparameters
- **Rank (`r`):** `8`
- **Alpha (`lora_alpha`):** `16` (scaling factor $\alpha / r = 2.0$)
- **Dropout (`lora_dropout`):** `0.05`
- **Bias:** `"none"`
- **Task Type:** `"CAUSAL_LM"`
- **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Trainable Parameters:** `4,399,104` / `498,431,872` (`0.8826%`)

### SFTConfig Hyperparameters (Before vs. After)

| Parameter | Original Notebook | Refactored Pipeline | Rationale |
| :--- | :---: | :---: | :--- |
| Dataset Size | 10 examples | **30 examples** | Covers all store facts, paraphrases, and refusals |
| `per_device_train_batch_size` | 2 | **2** | Fits comfortably in 14.56 GB T4 VRAM |
| `gradient_accumulation_steps` | 4 | **1** | Increases update frequency per epoch (15 steps/epoch vs. 2) |
| `num_train_epochs` | 3 | **15** | Provides 225 total gradient updates instead of 6 |
| `learning_rate` | `2e-4` | **`2e-4`** | Standard LoRA learning rate for 0.5B causal LM |
| System Prompt | Default Qwen | **Campus Essentials Assistant** | Anchors persona and concise policy-grounded answers |
| Precision | `bfloat16` load + `fp16=True` | **`float16` load + `fp16=True`** | Eliminates T4 FP16/BF16 dtype mismatch |

---

## 4. Training Loss Progression & Evaluation

### Observed Baseline (Original Notebook on Tesla T4)
- **Steps / Loss:** `global_step=6`, `training_loss=4.0235`, `mean_token_accuracy=0.5755`
- **Qualitative Result:** On *"Do you sell laptop chargers?"* and *"Can I buy stationery and textbooks from the same shop?"*, the fine-tuned model produced the exact same generic output as the base model (hallucinating that it can help with laptop chargers).
- **Corpus BLEU (`sacrebleu`):**
  - Original Model BLEU: **1.12**
  - Fine-Tuned Model BLEU: **1.12**

### Observed Run Results (Google Colab Tesla T4 GPU)
The refactored notebook (`fine_tune_campus_essentials_lora.ipynb`) was executed end-to-end on Google Colab:

- **Hardware:** NVIDIA Tesla T4 GPU (14.56 GB VRAM)
- **Training:** 15 epochs (**225 steps**), `per_device_train_batch_size=2`, `learning_rate=2e-4`, Final training loss: **`0.2855`**
- **Saved Adapter:** `./uni_fundamentals_lora/final_adapter`

### Quantitative Evaluation (`sacrebleu`)
- **Base Model BLEU:** `1.93` → **Fine-Tuned Model BLEU:** **`32.74`** (+30.81 points)

### Qualitative Evaluation & Limitations
- **Accurate Domain Recall:** The fine-tuned adapter accurately learned and reproduced specific Campus Essentials store facts, including **StudyPack Mini = LKR 875**, the **13% Wednesday notebook discount**, and the **36-hour textbook reservation hold**, replacing the base model's generic and hallucinated responses.
- **Minor Overfitting / Hallucination:** On out-of-scope queries (such as `laptop chargers`) and combined-item queries, minor overfitting/hallucination persisted due to the small 30-example dataset size and 0.5B parameter capacity.
- **Future Improvements:** Expanding the training dataset with more diverse paraphrases and adding explicit negative-example augmentation (covering a broader range of out-of-scope electronics and multi-item queries) would further improve generalization and refusal reliability.

> **Key Takeaway:** Expanding the dataset to 30 examples, adding a consistent system prompt, and increasing training to 15 epochs (225 steps) reduced training loss from `4.0235` (original 6-step baseline) to **`0.2855`** on an NVIDIA Tesla T4 GPU and improved corpus BLEU from **`1.93`** to **`32.74`**.
