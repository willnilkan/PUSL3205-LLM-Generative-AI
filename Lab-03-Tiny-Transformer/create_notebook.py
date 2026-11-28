"""
Script to generate the clean, student-friendly Jupyter notebook: tiny_transformer_lab.ipynb
Includes:
- Clear markdown headings and explanations for Steps 1 through 11 + Optional Gradio
- Well-commented, modular code matching the lab sheet requirements
- Safe execution in both local and Google Colab environments
"""

import json

cells = []

def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    })

def add_code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().split("\n")]
    })

# Title and Overview
add_md("""# PUSL 3205 - Large Language Models and Generative AI
## Lab Sheet 3: Developing a Tiny Transformer Language Model

**Practical:** Build, train, evaluate, and save a character-level Transformer language model from scratch.  
**Dataset:** [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (subset of 1,000 stories)  
**Architecture:** Decoder-only Transformer (Token & Positional Embeddings, Causal Multi-Head Self-Attention, Feed-Forward MLP, Residual Connections, Pre-Layer Normalization)  
**Deliverables:** Clean notebook, modular script, trained checkpoint, loss curves, generated samples, and ablation experiment table.
""")

# Setup & Imports
add_md("""---
### Step 1 (Setup) — Install Dependencies and Import Libraries
In this step, we install the necessary packages (`datasets`, `matplotlib`, `gradio`) if running in Google Colab, import core deep learning libraries (`torch`, `torch.nn`, `torch.nn.functional`), set random seeds for reproducibility (seed = 42), and identify our computing device (GPU/CUDA if available, else CPU).
""")

add_code("""# Optional installation for Google Colab environments
# !pip install -q datasets matplotlib gradio pandas

import os
import math
import time
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

# Set random seed across PyTorch and NumPy for exact experimental reproducibility
SEED = 42
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

# Select computing device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Execution Device: {device}")
""")

# Step 1: Load and Explore Dataset
add_md("""---
### Step 1 — Load and Explore the TinyStories Dataset
We load the first 1,000 stories from the `roneneldan/TinyStories` dataset and split them into 90% training (900 stories) and 10% validation (100 stories) using a fixed seed (42).

**Dataset Exploration:**
- We inspect multiple full stories to examine vocabulary simplicity and sentence structure.
- We quantitatively analyze story lengths (character counts and word counts) computing min, mean, median, and max.
- We visualize the length distributions using histograms.
""")

add_code("""# Step 1: Load dataset (first 1,000 stories) with offline caching fallback
data_parquet_path = "data/tinystories_1000.parquet"

if os.path.exists(data_parquet_path):
    print(f"Loading cached stories from: {data_parquet_path}")
    dataset = load_dataset("parquet", data_files=data_parquet_path, split="train[:1000]")
else:
    try:
        print("Loading roneneldan/TinyStories from Hugging Face Hub...")
        dataset = load_dataset("roneneldan/TinyStories", split="train[:1000]")
        os.makedirs("data", exist_ok=True)
        dataset.to_parquet(data_parquet_path)
    except Exception as e:
        raise RuntimeError(f"Error loading dataset: {e}")

# 90/10 Train-validation split with fixed seed
split_dataset = dataset.train_test_split(test_size=0.1, seed=SEED)
train_stories = list(split_dataset["train"]["text"])
val_stories = list(split_dataset["test"]["text"])

print(f"Total stories loaded:      {len(dataset)}")
print(f"Training stories (90%):    {len(train_stories)}")
print(f"Validation stories (10%):  {len(val_stories)}")

# Display sample full story
print("\\n--- Sample Exploration: Story 1 (Full Text) ---")
print(train_stories[0].strip())

# Quantitative exploration: Character and word count distributions
all_stories = train_stories + val_stories
char_lengths = [len(s) for s in all_stories]
word_lengths = [len(s.split()) for s in all_stories]

print("\\n--- Story Length Statistics ---")
print(f"Characters -> Min: {min(char_lengths)}, Mean: {np.mean(char_lengths):.1f}, Median: {np.median(char_lengths):.1f}, Max: {max(char_lengths)}")
print(f"Words      -> Min: {min(word_lengths)}, Mean: {np.mean(word_lengths):.1f}, Median: {np.median(word_lengths):.1f}, Max: {max(word_lengths)}")

# Plot distribution histograms
os.makedirs("outputs", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(char_lengths, bins=30, color="#2b5c8f", edgecolor="black", alpha=0.75)
axes[0].set_title("Story Length Distribution (Characters)")
axes[0].set_xlabel("Character Count")
axes[0].set_ylabel("Stories")
axes[0].grid(axis="y", linestyle="--", alpha=0.6)

axes[1].hist(word_lengths, bins=30, color="#d95f02", edgecolor="black", alpha=0.75)
axes[1].set_title("Story Length Distribution (Words)")
axes[1].set_xlabel("Word Count")
axes[1].set_ylabel("Stories")
axes[1].grid(axis="y", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("outputs/story_length_distribution.png", dpi=300)
plt.show()
""")

# Step 2: Preprocess Text
add_md("""---
### Step 2 — Preprocess Text (Character-Level Tokenization)
Language models operate on numerical identifiers rather than raw text strings. In this lab, we employ **character-level tokenization**:
- Every unique character in the combined corpus receives a unique integer index ($0$ to $V-1$).
- We build forward (`stoi`: string-to-index) and reverse (`itos`: index-to-string) mapping tables.
- We implement `encode()` and `decode()` functions and verify them using a round-trip test.
""")

add_code("""# Concatenate text corpora
train_text = "\\n".join(train_stories)
val_text = "\\n".join(val_stories)
full_text = train_text + "\\n" + val_text

# Construct vocabulary from unique characters
chars = sorted(list(set(full_text)))
vocab_size = len(chars)

# Build bidirectional mapping tables
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(text: str) -> List[int]:
    \"\"\"Converts a text string into a list of integer character IDs.\"\"\"
    return [stoi[ch] for ch in text if ch in stoi]

def decode(ids: List[int]) -> str:
    \"\"\"Converts a list of integer character IDs back into a string.\"\"\"
    return "".join([itos[int(i)] for i in ids if int(i) in itos])

print(f"Vocabulary size: {vocab_size} unique characters")
print(f"Vocabulary set:  {repr(''.join(chars))}")

# Round-trip encode/decode verification
sample_text = "Once upon a time"
encoded_ids = encode(sample_text)
decoded_text = decode(encoded_ids)

print(f"\\nRound-trip Verification:")
print(f"  Original: {sample_text}")
print(f"  Encoded:  {encoded_ids}")
print(f"  Decoded:  {decoded_text}")
assert sample_text == decoded_text, "Tokenization round-trip mismatch!"
print("  Status:   Round-trip check PASSED!")

# Convert datasets to 1D PyTorch tensors
train_data = torch.tensor(encode(train_text), dtype=torch.long)
val_data = torch.tensor(encode(val_text), dtype=torch.long)

print(f"\\nTraining tokens:   {len(train_data):,} characters")
print(f"Validation tokens: {len(val_data):,} characters")
""")

# Step 3: Preparing Training Data
add_md("""---
### Step 3 — Preparing Training Data (Next-Token Prediction Pairs)
Autoregressive language modeling is framed as self-supervised next-token prediction:
- An input sequence $x = (c_1, c_2, \\dots, c_T)$ is sampled of length `block_size` ($T=64$).
- The corresponding target sequence $y = (c_2, c_3, \\dots, c_{T+1})$ is shifted by exactly **one position** to the right.
- For every position $t \\in [1, T]$, the model learns to predict token $y_t$ conditioned strictly on preceding tokens $x_1, \\dots, x_t$.
""")

add_code("""block_size = 64  # Context window size
batch_size = 32  # Number of sequences processed in parallel

def get_batch(split_name: str = "train", batch_size: int = batch_size, block_size: int = block_size):
    \"\"\"Samples a batch of input sequences (x) and shifted target sequences (y).\"\"\"
    source = train_data if split_name == "train" else val_data
    # Sample random starting indices
    starts = torch.randint(len(source) - block_size - 1, (batch_size,))
    x = torch.stack([source[i:i + block_size] for i in starts])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)

# Sample and inspect a batch
x_sample, y_sample = get_batch("train", batch_size=batch_size, block_size=block_size)
print(f"Input batch shape  (x): {x_sample.shape} -> (batch_size, block_size)")
print(f"Target batch shape (y): {y_sample.shape} -> (batch_size, block_size)")

# Display side-by-side token offset
print("\\n--- Demonstration of Target Shift Offset (First 15 tokens of sequence 0) ---")
print(f"{'Pos':<5} | {'Input Token x[pos]':<20} | {'Target Token y[pos]':<20}")
print("-" * 50)
for p in range(15):
    x_ch = repr(itos[x_sample[0, p].item()])
    y_ch = repr(itos[y_sample[0, p].item()])
    print(f"{p:<5} | {x_ch:<20} | {y_ch:<20}")
""")

# Step 4: Build Transformer Architecture
add_md("""---
### Step 4 — Build the Transformer Architecture
We implement a custom, modular decoder-only Transformer with all fundamental architectural components explicitly visible:

1. **Token Embeddings (`token_emb`)**: Maps character IDs to dense continuous vectors of dimension $d_{\\text{model}} = 64$.
2. **Positional Embeddings (`pos_emb`)**: Provides spatial order information ($0$ to `block_size - 1`).
3. **Masked Multi-Head Self-Attention (`CausalSelfAttention`)**:
   - Computes linear projections for Queries ($Q$), Keys ($K$), and Values ($V$).
   - Computes scaled dot-product attention scores: $\\text{Score} = \\frac{QK^T}{\\sqrt{d_k}}$.
   - Applies an upper-triangular **causal mask** (setting future token positions to $-\\infty$) to enforce autoregressive causality.
   - Computes attention weights via softmax and multiplies by $V$.
4. **Feed-Forward MLP (`FeedForward`)**: Position-wise two-layer network expanding $d_{\\text{model}} \\to d_{\\text{ff}} = 128 \\to d_{\\text{model}}$ with smooth **GELU** activations.
5. **Residual Connections (`x = x + sublayer(x)`)**: Prevents vanishing gradients across deeper stacks.
6. **Pre-Layer Normalization (`LayerNorm`)**: Normalizes activations before each sublayer for optimal training stability, with a final LayerNorm before the language model head (`lm_head`).
""")

add_code("""@dataclass
class ModelConfig:
    \"\"\"Configurable hyperparameters for the Tiny Transformer model.\"\"\"
    vocab_size: int = vocab_size
    block_size: int = 64          # Context length
    d_model: int = 64             # Hidden dimension
    num_heads: int = 2            # Number of attention heads
    num_layers: int = 2           # Number of Transformer blocks
    dim_feedforward: int = 128    # MLP inner dimension
    dropout: float = 0.0          # Dropout probability


class CausalSelfAttention(nn.Module):
    \"\"\"
    Masked Multi-Head Self-Attention.
    Projects inputs into Queries, Keys, and Values across multiple heads.
    Employs a causal lower-triangular mask to prevent future token leakage.
    \"\"\"
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.d_model % config.num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads
        self.d_model = config.d_model

        # Query, Key, Value linear projections
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)

        # Output projection
        self.out_proj = nn.Linear(config.d_model, config.d_model)

        # Causal mask buffer (lower-triangular matrix)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # Batch size, Sequence length, Embedding dimension

        # Project and split into multi-head representations: (B, num_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # Causal masking: prevent attending to future tokens
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        # Softmax probabilities over key dimension
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Compute weighted context representations
        out = attn_weights @ v

        # Concatenate heads and project back to d_model
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    \"\"\"Position-wise Feed-Forward Network (MLP) with GELU activation.\"\"\"
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.dim_feedforward)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(config.dim_feedforward, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    \"\"\"
    Transformer Block utilizing the Pre-LayerNorm (Pre-LN) formulation:
      1. x = x + SelfAttention(LayerNorm(x))
      2. x = x + FeedForward(LayerNorm(x))
    \"\"\"
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    \"\"\"Full character-level Tiny Transformer Language Model.\"\"\"
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.block_size, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size)

        # Apply weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block_size {self.config.block_size}"

        positions = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), targets.view(-1))

        return logits, loss
""")

# Step 5: Initialize Model & Optimizer
add_md("""---
### Step 5 — Initialize Model, Loss Function, and Optimizer
- **Parameter Initialization**: All linear projections and embeddings are initialized with a standard normal distribution ($\\mu=0, \\sigma=0.02$) and zero biases.
- **Optimizer**: AdamW with learning rate $\\eta = 10^{-3}$ and weight decay $\\lambda = 0.01$.
- **Loss Function**: Cross-Entropy Loss over the vocabulary distribution.
""")

add_code("""# Instantiate baseline configuration
baseline_config = ModelConfig(
    vocab_size=vocab_size,
    block_size=64,
    d_model=64,
    num_heads=2,
    num_layers=2,
    dim_feedforward=128,
    dropout=0.0
)

model = TinyTransformer(baseline_config).to(device)

# Configure AdamW optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

# Count total parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Total Parameters:     {total_params:,}")
print(f"Trainable Parameters: {trainable_params:,}")

# Parameter breakdown
print(\"\\n--- Layer-by-Layer Parameter Breakdown ---\")
for name, param in model.named_parameters():
    print(f"  {name:<30} {str(tuple(param.shape)):<18} {param.numel():>8,}")
""")

# Step 6 & 7: Train & Monitor
add_md("""---
### Step 6 & 7 — Train the Model and Monitor Learning Curves
We train the baseline model for **15 epochs**, with **100 optimization steps per epoch** and a batch size of **32**.
- We compute forward passes and cross-entropy loss.
- We clip gradients to a maximum norm of $1.0$ (`clip_grad_norm_`) to prevent gradient explosions.
- We track training loss and validation loss at each epoch and plot the learning curves to `outputs/loss_curve.png`.
""")

add_code("""@torch.no_grad()
def evaluate(model, split_name="val", num_batches=10):
    \"\"\"Computes mean cross-entropy loss over a given number of evaluation batches.\"\"\"
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = get_batch(split_name, batch_size=32, block_size=64)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))

epochs = 15
steps_per_epoch = 100

train_history = []
val_history = []

t0 = time.time()
print(\"Starting baseline training...\\n\")

for epoch in range(epochs):
    model.train()
    epoch_losses = []

    for step in range(steps_per_epoch):
        x, y = get_batch(\"train\", batch_size=32, block_size=64)

        logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Gradient clipping to stabilize backpropagation
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        epoch_losses.append(loss.item())

    train_loss = float(np.mean(epoch_losses))
    val_loss = evaluate(model, split_name=\"val\", num_batches=10)

    train_history.append(train_loss)
    val_history.append(val_loss)

    print(f\"Epoch {epoch + 1:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}\")

print(f\"\\nTraining finished in {time.time() - t0:.2f} seconds.\")

# Plot training and validation loss curves
plt.figure(figsize=(9, 5))
epochs_range = range(1, epochs + 1)
plt.plot(epochs_range, train_history, 'o-', label='Training Loss', color='#1f77b4', linewidth=2)
plt.plot(epochs_range, val_history, 's-', label='Validation Loss', color='#ff7f0e', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Cross-Entropy Loss', fontsize=12)
plt.title('Tiny Transformer Learning Curves (15 Epochs)', fontsize=14, fontweight='bold')
plt.xticks(epochs_range)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('outputs/loss_curve.png', dpi=300)
plt.show()
""")

# Step 8: Evaluate Model
add_md("""---
### Step 8 — Evaluate the Model (Perplexity & Baseline Comparison)
We calculate the final validation loss and **perplexity**:
$$\\text{Perplexity} = \\exp(\\mathcal{L}_{\\text{val}})$$
Perplexity measures the effective branching factor: how many tokens the model is uncertain between at each step.

**Theoretical Random-Guess Baseline:**
For a vocabulary of size $V = 75$, a uniform random guess predicts each character with probability $\\frac{1}{V}$.
- Theoretical Baseline Loss: $\\mathcal{L}_{\\text{random}} = -\\ln(1/V) = \\ln(75) \\approx 4.317$
- Theoretical Baseline Perplexity: $\\exp(\\ln(V)) = V = 75.0$
""")

add_code("""final_val_loss = evaluate(model, split_name=\"val\", num_batches=20)
final_val_perplexity = math.exp(final_val_loss)

baseline_random_loss = math.log(vocab_size)
baseline_random_ppl = float(vocab_size)

print(f\"Vocabulary Size (V):              {vocab_size}\")
print(f\"Random Guess Baseline Loss:       {baseline_random_loss:.4f}  (= ln({vocab_size}))\")
print(f\"Random Guess Baseline Perplexity: {baseline_random_ppl:.2f}  (= {vocab_size})\")
print(f\"-\" * 55)
print(f\"Model Final Validation Loss:      {final_val_loss:.4f}\")
print(f\"Model Final Validation Perplexity:{final_val_perplexity:.2f}\")
print(f\"Perplexity Improvement:           {baseline_random_ppl - final_val_perplexity:.2f} ({(1.0 - final_val_perplexity / baseline_random_ppl) * 100:.1f}% reduction over random guessing)\")
""")

# Step 9: Autoregressive Story Generation
add_md("""---
### Step 9 — Generate Stories (Autoregressive Sampling)
We implement `generate()` to produce text continuations:
1. Filters any input characters absent from the vocabulary.
2. Crops context to `block_size` to stay within positional embedding boundaries.
3. Scales logits by **temperature** ($T$):
   - Lower $T$ ($0.5$): sharper distribution, more conservative, repetitive text.
   - Higher $T$ ($1.0$): flatter distribution, more diverse, potentially noisy text.
4. Optionally applies **Top-K filtering** to restrict sampling to the top $k$ candidate tokens.
5. Samples next token using `torch.multinomial` and appends it to the sequence.
""")

add_code("""def generate(
    model: TinyTransformer,
    prompt: str,
    max_new_chars: int = 150,
    temperature: float = 0.8,
    top_k: Optional[int] = 20,
    device: str = device
) -> str:
    \"\"\"Autoregressively generates text continuation from a starting prompt.\"\"\"
    model.eval()

    # Filter out characters not in vocabulary
    valid_prompt = \"\".join([ch for ch in prompt if ch in stoi])
    if not valid_prompt:
        valid_prompt = \" \"

    # Encode prompt into token tensor
    idx = torch.tensor([[stoi[ch] for ch in valid_prompt]], dtype=torch.long, device=device)

    for _ in range(max_new_chars):
        # Crop context to block_size if sequence exceeds context length
        idx_cond = idx[:, -model.config.block_size:]

        with torch.no_grad():
            logits, _ = model(idx_cond)
            # Focus only on logits at the final time step
            logits = logits[:, -1, :]

            # Temperature scaling
            temperature = max(temperature, 1e-5)
            logits = logits / temperature

            # Top-K filtering
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float(\"Inf\")

            # Compute probability distribution
            probs = F.softmax(logits, dim=-1)

            # Sample next token index
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to running sequence
            idx = torch.cat((idx, idx_next), dim=1)

    return decode(idx[0].tolist())

# Test generation across multiple prompts and temperatures
test_prompts = [
    \"Once upon a time\",
    \"The little dog\",
    \"One day a girl named Lily\"
]
temperatures = [0.5, 0.8, 1.0]

for p in test_prompts:
    print(f\"\\n{'='*65}\\nPROMPT: {repr(p)}\\n{'='*65}\")
    for temp in temperatures:
        sample = generate(model, prompt=p, max_new_chars=160, temperature=temp, top_k=20)
        print(f\"\\n[Temperature = {temp:.1f}]:\")
        print(sample)
""")

# Step 10: Controlled Ablation Experiments
add_md("""---
### Step 10 — Controlled Ablation Experiments
We conduct a systematic controlled experiment changing **one variable at a time** from the baseline:
- **Number of Layers**: 1, 2 (baseline), 4
- **Attention Heads**: 1, 2 (baseline), 4
- **Training Epochs**: 5, 15 (baseline), 30

We measure parameter count, final training loss, validation loss, perplexity, and inspect generated text.
""")

add_code("""# Run ablations and record metrics
experiments = [
    (\"Baseline (2 layers, 2 heads, 15 epochs)\", \"Baseline\", 2, 2, 15),
    (\"Layer Ablation: 1 Layer\", \"Layers = 1\", 1, 2, 15),
    (\"Layer Ablation: 4 Layers\", \"Layers = 4\", 4, 2, 15),
    (\"Head Ablation: 1 Head\", \"Heads = 1\", 2, 1, 15),
    (\"Head Ablation: 4 Heads\", \"Heads = 4\", 2, 4, 15),
    (\"Epochs Ablation: 5 Epochs\", \"Epochs = 5\", 2, 2, 5),
    (\"Epochs Ablation: 30 Epochs\", \"Epochs = 30\", 2, 2, 30)
]

exp_results = []

for exp_name, var_label, n_layers, n_heads, n_epochs in experiments:
    print(f\"Running {exp_name}...\")
    torch.manual_seed(SEED)

    cfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=64,
        d_model=64,
        num_heads=n_heads,
        num_layers=n_layers,
        dim_feedforward=128,
        dropout=0.0
    )
    exp_model = TinyTransformer(cfg).to(device)
    param_count = sum(p.numel() for p in exp_model.parameters())
    exp_opt = torch.optim.AdamW(exp_model.parameters(), lr=1e-3, weight_decay=0.01)

    for ep in range(n_epochs):
        exp_model.train()
        for step in range(100):
            x, y = get_batch(\"train\", batch_size=32, block_size=64)
            logits, loss = exp_model(x, y)
            exp_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(exp_model.parameters(), 1.0)
            exp_opt.step()

    final_tr = loss.item()
    final_vl = evaluate(exp_model, \"val\", num_batches=15)
    final_pp = math.exp(final_vl)

    sample_gen = generate(exp_model, \"Once upon a time\", max_new_chars=120, temperature=0.8, top_k=20)

    exp_results.append({
        \"Experiment\": exp_name,
        \"Variable\": var_label,
        \"Layers\": n_layers,
        \"Heads\": n_heads,
        \"Epochs\": n_epochs,
        \"Parameters\": param_count,
        \"Train Loss\": round(final_tr, 4),
        \"Val Loss\": round(final_vl, 4),
        \"Perplexity\": round(final_pp, 2),
        \"Sample\": sample_gen[:100].replace(\"\\n\", \" \") + \"...\"
    })

df_experiments = pd.DataFrame(exp_results)
df_experiments.to_csv(\"outputs/experiments.csv\", index=False)
display(df_experiments[[\"Experiment\", \"Parameters\", \"Train Loss\", \"Val Loss\", \"Perplexity\"]])

# Plot comparison charts
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].barh(df_experiments[\"Variable\"], df_experiments[\"Val Loss\"], color=\"#2b5c8f\", edgecolor=\"black\")
axes[0].set_xlabel(\"Validation Loss (lower is better)\")
axes[0].set_title(\"Validation Loss Comparison\", fontweight=\"bold\")
axes[0].grid(axis=\"x\", linestyle=\"--\", alpha=0.6)

axes[1].barh(df_experiments[\"Variable\"], df_experiments[\"Perplexity\"], color=\"#2ca02c\", edgecolor=\"black\")
axes[1].set_xlabel(\"Perplexity (lower is better)\")
axes[1].set_title(\"Perplexity Comparison\", fontweight=\"bold\")
axes[1].grid(axis=\"x\", linestyle=\"--\", alpha=0.6)

axes[2].barh(df_experiments[\"Variable\"], df_experiments[\"Parameters\"], color=\"#9467bd\", edgecolor=\"black\")
axes[2].set_xlabel(\"Parameter Count\")
axes[2].set_title(\"Model Parameters\", fontweight=\"bold\")
axes[2].grid(axis=\"x\", linestyle=\"--\", alpha=0.6)

plt.tight_layout()
plt.savefig(\"outputs/experiments_comparison.png\", dpi=300)
plt.show()
""")

# Step 11: Save and Reload Model
add_md("""---
### Step 11 — Save the Model and Verify Reload
We save the trained model weights (`state_dict`), vocabulary characters (`chars`), mapping dictionary (`stoi`), vocabulary size, and architecture configuration to a `.pt` checkpoint.

We then write an independent `load_model()` routine that initializes a fresh model instance from the saved checkpoint and generates a story, proving seamless persistence and reloadability.
""")

add_code("""# Save model checkpoint
checkpoint = {
    \"model_state_dict\": model.state_dict(),
    \"chars\": chars,
    \"vocab_size\": vocab_size,
    \"stoi\": stoi,
    \"itos\": itos,
    \"config\": asdict(model.config)
}

checkpoint_path = \"outputs/tiny_transformer.pt\"
torch.save(checkpoint, checkpoint_path)
torch.save(checkpoint, \"tiny_transformer.pt\")  # Root copy
print(f\"Model checkpoint successfully saved to: {checkpoint_path}\")

# Reload verification function
def load_model(checkpoint_path: str, device: str = device):
    \"\"\"Reconstructs and loads the model into a fresh state from a checkpoint.\"\"\"
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ModelConfig(**ckpt[\"config\"])
    reloaded_model = TinyTransformer(cfg).to(device)
    reloaded_model.load_state_dict(ckpt[\"model_state_dict\"])
    reloaded_model.eval()
    return reloaded_model

fresh_model = load_model(checkpoint_path, device=device)
print(\"Model reloaded successfully into fresh instance!\")

# Verify text generation from reloaded model
test_prompt = \"Once upon a time\"
reloaded_text = generate(fresh_model, prompt=test_prompt, max_new_chars=100, temperature=0.8, top_k=20)
print(f\"\\nSample generated from RELOADED model:\\n{reloaded_text}\")
""")

# Optional: Gradio Chat Interface
add_md("""---
### Optional — Interactive Gradio Chat Interface
We provide a user-friendly web interface using **Gradio**:
- Features interactive sliders for temperature ($0.1$ to $1.5$) and generation length ($50$ to $400$).
- Gracefully handles empty inputs and filters unsupported characters.
- Generates stories interactively using the trained Tiny Transformer.
""")

add_code("""import gradio as gr

def chat_interface(message: str, history, temperature: float, max_new_chars: int, top_k: int):
    if not message or not message.strip():
        return \"Please enter a prompt (e.g., 'Once upon a time').\"

    supported = \"\".join([ch for ch in message if ch in stoi])
    if not supported:
        return \"None of the characters in your input exist in the dataset vocabulary. Please use standard characters.\"

    try:
        continuation = generate(
            fresh_model,
            prompt=supported,
            max_new_chars=int(max_new_chars),
            temperature=float(temperature),
            top_k=int(top_k),
            device=device
        )
        return continuation
    except Exception as e:
        return f\"Generation failed: {type(e).__name__}: {e}\"

demo = gr.Interface(
    fn=chat_interface,
    inputs=[
        gr.Textbox(label=\"Story Prompt\", value=\"Once upon a time\", lines=2),
        gr.State([]),
        gr.Slider(0.1, 1.5, value=0.8, step=0.05, label=\"Temperature\"),
        gr.Slider(50, 400, value=150, step=10, label=\"Max Characters\"),
        gr.Slider(1, 50, value=20, step=1, label=\"Top-K\")
    ],
    outputs=gr.Textbox(label=\"Generated Story\", lines=10),
    title=\"📖 Tiny Transformer Story Generator\",
    description=\"An autoregressive character-level Transformer trained from scratch on TinyStories.\"
)

# Launch demo (set share=True in Colab if public URL is needed)
demo.launch(inline=True, share=False)
""")

# Build final notebook object
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("tiny_transformer_lab.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"Successfully generated tiny_transformer_lab.ipynb with {len(cells)} cells!")
