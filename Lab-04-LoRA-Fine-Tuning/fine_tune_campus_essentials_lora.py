"""
Fine-Tuning Qwen2.5-0.5B-Instruct with LoRA for Campus Essentials Support.

This standalone script trains a LoRA adapter on a curated 30-example Q&A dataset
for the Campus Essentials university store, compares Base vs. Fine-Tuned outputs
on unseen/paraphrased and out-of-scope queries, and evaluates both models using
corpus BLEU (sacrebleu).
"""

import gc
import torch
import pandas as pd
import sacrebleu
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "./uni_fundamentals_lora"
ADAPTER_DIR = f"{OUTPUT_DIR}/final_adapter"
SYSTEM_PROMPT = (
    "You are a helpful customer support assistant for Campus Essentials, "
    "the university campus store. Answer concisely and accurately based on store policies."
)

CAMPUS_ESSENTIALS_QA = [
    {
        "question": "What products does Campus Essentials sell?",
        "answer": "Campus Essentials sells notebooks, pens, textbooks, USB drives, water bottles, and university merchandise.",
    },
    {
        "question": "Can I buy stationery and textbooks at Campus Essentials?",
        "answer": "Yes. Campus Essentials sells both stationery items such as notebooks and pens as well as selected textbooks in the same store.",
    },
    {
        "question": "How much does a standard notebook cost?",
        "answer": "A standard notebook costs LKR 350.",
    },
    {
        "question": "What is the price of a notebook at Campus Essentials?",
        "answer": "Standard notebooks are priced at LKR 350 each.",
    },
    {
        "question": "How much does the StudyPack Mini cost?",
        "answer": "The StudyPack Mini costs LKR 875.",
    },
    {
        "question": "What is the StudyPack Mini?",
        "answer": "The StudyPack Mini is a bundled stationery pack sold at Campus Essentials for LKR 875.",
    },
    {
        "question": "Do you offer any discounts on Wednesdays?",
        "answer": "Yes. Students receive a 13% discount on notebooks every Wednesday.",
    },
    {
        "question": "How much is the Wednesday discount for notebooks?",
        "answer": "On Wednesdays, Campus Essentials offers a 13% discount on notebooks for students.",
    },
    {
        "question": "Do you sell computer science textbooks?",
        "answer": "Yes. Selected computer science textbooks are available, subject to stock availability.",
    },
    {
        "question": "Where is Campus Essentials located?",
        "answer": "Campus Essentials is located beside the university library.",
    },
    {
        "question": "How do I find the Campus Essentials store on campus?",
        "answer": "You can find Campus Essentials right beside the university library.",
    },
    {
        "question": "What time does the shop open?",
        "answer": "Campus Essentials opens at 8:30 AM from Monday to Friday.",
    },
    {
        "question": "What are Campus Essentials' store hours?",
        "answer": "The store is open Monday to Friday from 8:30 AM to 5:00 PM, and is closed on weekends.",
    },
    {
        "question": "Is Campus Essentials open on Saturdays or Sundays?",
        "answer": "No. Campus Essentials is open Monday to Friday starting at 8:30 AM and is closed on weekends.",
    },
    {
        "question": "Can I pay by card?",
        "answer": "Yes. Campus Essentials accepts cash as well as debit and credit cards.",
    },
    {
        "question": "What payment methods are accepted at the campus store?",
        "answer": "You can pay with cash, debit cards, or credit cards at Campus Essentials.",
    },
    {
        "question": "Can I return a damaged product?",
        "answer": "Yes. Customers can request an exchange for a damaged product by presenting the receipt within 7 days of purchase.",
    },
    {
        "question": "How many days do I have to exchange a defective item?",
        "answer": "Damaged or defective items can be exchanged within 7 days of purchase if you present your original receipt.",
    },
    {
        "question": "Can I return an item without a receipt?",
        "answer": "No. A valid receipt is required to request an exchange for a damaged product within 7 days of purchase.",
    },
    {
        "question": "Can I reserve a textbook?",
        "answer": "Yes. Customers can request a textbook reservation by contacting the shop, subject to stock availability.",
    },
    {
        "question": "How long do you hold reserved textbooks?",
        "answer": "Textbook reservations are held for 36 hours.",
    },
    {
        "question": "What happens if I do not pick up my reserved textbook within 36 hours?",
        "answer": "Textbook reservations are held for 36 hours, after which unclaimed books are released back to general stock.",
    },
    {
        "question": "Do you sell USB drives?",
        "answer": "Yes. USB drives are available in selected storage capacities.",
    },
    {
        "question": "Can I buy a flash drive at Campus Essentials?",
        "answer": "Yes. Campus Essentials stocks USB flash drives in selected storage capacities.",
    },
    {
        "question": "Are university-branded T-shirts available?",
        "answer": "Yes. University-branded T-shirts are available in selected sizes.",
    },
    {
        "question": "What university merchandise can I buy at the store?",
        "answer": "Campus Essentials carries university merchandise including university-branded T-shirts in selected sizes and water bottles.",
    },
    {
        "question": "Do you sell pens and water bottles?",
        "answer": "Yes. Campus Essentials sells pens and water bottles alongside notebooks, textbooks, USB drives, and university merchandise.",
    },
    {
        "question": "Do you sell electronics like headphones or power banks?",
        "answer": "No. Campus Essentials does not sell consumer electronics such as headphones, power banks, or charging cables. We focus on stationery, textbooks, USB drives, water bottles, and university merchandise.",
    },
    {
        "question": "Can I buy snacks or coffee at Campus Essentials?",
        "answer": "No. Campus Essentials does not sell food, snacks, or beverages. We only carry stationery, textbooks, USB drives, water bottles, and university merchandise.",
    },
    {
        "question": "Do you offer printing or photocopying services?",
        "answer": "No. Campus Essentials is a retail campus store and does not provide printing or photocopying services.",
    },
]

EVAL_BENCHMARK = [
    {
        "question": "How much is the StudyPack Mini?",
        "reference": "The StudyPack Mini costs LKR 875.",
    },
    {
        "question": "What is the Wednesday notebook discount?",
        "reference": "Students receive a 13% discount on notebooks on Wednesdays.",
    },
    {
        "question": "How long are textbook reservations held?",
        "reference": "Textbook reservations are held for 36 hours.",
    },
    {
        "question": "Do you sell laptop chargers?",
        "reference": "No. Campus Essentials does not sell laptop chargers or consumer electronics; we sell stationery, textbooks, USB drives, water bottles, and university merchandise.",
    },
    {
        "question": "Can I buy stationery and textbooks from the same shop?",
        "reference": "Yes. Campus Essentials sells both stationery such as notebooks and pens as well as selected textbooks.",
    },
]


def format_example(example: dict, tokenizer: AutoTokenizer) -> dict:
    """Format a Q&A pair using the model's chat template and system prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["answer"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


def generate_answer(model, tokenizer, question: str) -> str:
    """Generate a deterministic answer using the consistent store system prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    model.eval()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu.name} ({round(gpu.total_memory / 1024**3, 2)} GB)")
        dtype = torch.float16
    else:
        print("No GPU available; using FP32 on CPU")
        dtype = torch.float32

    dataset = Dataset.from_list(CAMPUS_ESSENTIALS_QA)
    print(f"Dataset size: {len(dataset)} examples")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=torch.cuda.is_available(),
    )
    print(f"Loaded {MODEL_NAME} ({model.num_parameters():,} parameters)")

    train_dataset = dataset.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=dataset.column_names,
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=15,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        bf16=False,
        gradient_checkpointing=torch.cuda.is_available(),
        dataloader_pin_memory=torch.cuda.is_available(),
        max_length=512,
        dataset_text_field="text",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    train_result = trainer.train()
    print(f"Training complete. Final train loss: {train_result.training_loss:.4f}")

    trainer.model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print(f"LoRA adapter saved to: {ADAPTER_DIR}")

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=torch.cuda.is_available(),
    )
    questions = [item["question"] for item in EVAL_BENCHMARK]
    references = [item["reference"] for item in EVAL_BENCHMARK]

    base_answers = [generate_answer(base_model, tokenizer, q) for q in questions]

    fine_tuned_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    finetuned_answers = [
        generate_answer(fine_tuned_model, tokenizer, q) for q in questions
    ]

    results_df = pd.DataFrame(
        {
            "Question": questions,
            "Reference Answer": references,
            "Base Model": base_answers,
            "Fine-Tuned Model": finetuned_answers,
        }
    )
    print("\n=== Base vs. Fine-Tuned Model Comparison ===")
    print(results_df.to_string(index=False))

    base_bleu = sacrebleu.corpus_bleu(base_answers, [references])
    ft_bleu = sacrebleu.corpus_bleu(finetuned_answers, [references])
    print(f"\nBase Model BLEU:       {base_bleu.score:.2f}")
    print(f"Fine-Tuned Model BLEU: {ft_bleu.score:.2f}")


if __name__ == "__main__":
    main()

