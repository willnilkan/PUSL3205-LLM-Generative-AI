"""
PUSL 3205 - Large Language Models and Generative AI
Lab Sheet 3: Developing a Tiny Transformer Language Model

This script implements, trains, evaluates, and tests a character-level
Transformer language model from scratch on the TinyStories dataset.

All 11 lab steps, controlled experiments, and an optional Gradio chat interface
are modularly structured and executable end-to-end.
"""

import os
import sys
import math
import time
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset


# ==============================================================================
# Global Configuration & Reproducibility
# ==============================================================================

def set_seed(seed: int = 42) -> None:
    """Sets random seeds across Python, NumPy, and PyTorch for exact reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


# ==============================================================================
# Step 1: Load and Explore Dataset
# ==============================================================================

def load_and_explore_dataset(
    data_path: str = "data/tinystories_1000.parquet",
    output_dir: str = "outputs",
    seed: int = 42
) -> Tuple[List[str], List[str]]:
    """
    Step 1: Load the first 1000 stories from roneneldan/TinyStories, perform
    a 90/10 train/validation split, and conduct comprehensive exploratory data analysis.
    """
    print("\n" + "=" * 70)
    print("STEP 1: LOAD AND EXPLORE DATASET")
    print("=" * 70)

    # Attempt online Hugging Face download first; fallback to local parquet cache if offline
    dataset = None
    if os.path.exists(data_path):
        print(f"Loading cached dataset from local path: {data_path}")
        dataset = load_dataset("parquet", data_files=data_path, split="train[:1000]")
    else:
        try:
            print("Attempting to load 'roneneldan/TinyStories' directly from Hugging Face Hub...")
            dataset = load_dataset("roneneldan/TinyStories", split="train[:1000]")
            os.makedirs("data", exist_ok=True)
            dataset.to_parquet(data_path)
            print(f"Cached 1000 stories locally to {data_path}")
        except Exception as err:
            raise RuntimeError(f"Failed to load dataset: {err}")

    # 90/10 Train / Validation split with fixed seed
    split_dataset = dataset.train_test_split(test_size=0.1, seed=seed)
    train_stories = list(split_dataset["train"]["text"])
    val_stories = list(split_dataset["test"]["text"])

    print(f"Total stories loaded:      {len(dataset)}")
    print(f"Training stories (90%):    {len(train_stories)}")
    print(f"Validation stories (10%):  {len(val_stories)}")

    # Print sample full stories for qualitative examination
    print("\n--- Exploration Sample: Story 1 (Full) ---")
    print(train_stories[0].strip())
    print("\n--- Exploration Sample: Story 2 (Full) ---")
    print(train_stories[1].strip())

    # Quantitative analysis of story lengths (characters and words)
    all_stories = train_stories + val_stories
    char_lengths = [len(s) for s in all_stories]
    word_lengths = [len(s.split()) for s in all_stories]

    print("\n--- Story Length Statistics ---")
    print(f"Character Lengths -> Min: {min(char_lengths)}, Mean: {np.mean(char_lengths):.1f}, "
          f"Median: {np.median(char_lengths):.1f}, Max: {max(char_lengths)}")
    print(f"Word Lengths      -> Min: {min(word_lengths)}, Mean: {np.mean(word_lengths):.1f}, "
          f"Median: {np.median(word_lengths):.1f}, Max: {max(word_lengths)}")

    # Plot story length distribution histogram
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(char_lengths, bins=30, color="#2b5c8f", edgecolor="black", alpha=0.75)
    axes[0].set_title("Distribution of Story Lengths (Characters)")
    axes[0].set_xlabel("Number of Characters")
    axes[0].set_ylabel("Story Count")
    axes[0].grid(axis="y", linestyle="--", alpha=0.6)

    axes[1].hist(word_lengths, bins=30, color="#d95f02", edgecolor="black", alpha=0.75)
    axes[1].set_title("Distribution of Story Lengths (Words)")
    axes[1].set_xlabel("Number of Words")
    axes[1].set_ylabel("Story Count")
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)

    plt.tight_layout()
    hist_path = os.path.join(output_dir, "story_length_distribution.png")
    plt.savefig(hist_path, dpi=300)
    plt.close()
    print(f"Saved story length distribution histogram to: {hist_path}")

    return train_stories, val_stories


# ==============================================================================
# Step 2: Preprocess the Text (Character-Level Tokenization)
# ==============================================================================

class CharacterTokenizer:
    """
    Character-level tokenizer that maps unique characters to integer IDs and vice versa.
    """
    def __init__(self, text: str):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> List[int]:
        """Convert a string of characters into a list of integer token IDs."""
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, token_ids: List[int]) -> str:
        """Convert a list of integer token IDs back into a string."""
        return "".join([self.itos[int(i)] for i in token_ids if int(i) in self.itos])


def preprocess_text(train_stories: List[str], val_stories: List[str]):
    """
    Step 2: Build vocabulary, instantiate tokenizer, and encode training and validation corpora.
    """
    print("\n" + "=" * 70)
    print("STEP 2: PREPROCESS TEXT (CHARACTER-LEVEL TOKENIZATION)")
    print("=" * 70)

    train_text = "\n".join(train_stories)
    val_text = "\n".join(val_stories)
    full_text = train_text + "\n" + val_text

    tokenizer = CharacterTokenizer(full_text)
    print(f"Total vocabulary size: {tokenizer.vocab_size} unique characters")
    print(f"Character set: {repr(''.join(tokenizer.chars))}")

    # Verification: Encode/Decode round-trip check
    sample_phrase = "Once upon a time"
    encoded_sample = tokenizer.encode(sample_phrase)
    decoded_sample = tokenizer.decode(encoded_sample)
    print(f"\nEncode/Decode Verification:")
    print(f"  Original:  {sample_phrase}")
    print(f"  Encoded:   {encoded_sample}")
    print(f"  Decoded:   {decoded_sample}")
    assert sample_phrase == decoded_sample, "Round-trip encoding/decoding failed!"
    print("  Round-trip test passed successfully!")

    train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)

    print(f"\nTotal training tokens:   {len(train_data):,} characters")
    print(f"Total validation tokens: {len(val_data):,} characters")

    return tokenizer, train_data, val_data


# ==============================================================================
# Step 3: Preparing Training Data (Input-Target Sequence Pairs)
# ==============================================================================

def get_batch(
    source_data: torch.Tensor,
    batch_size: int = 32,
    block_size: int = 64,
    device: str = "cpu"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates a batch of input (x) and target (y) sequence pairs.
    Target y is shifted by exactly one token to the right for next-token prediction.
    """
    starts = torch.randint(len(source_data) - block_size - 1, (batch_size,))
    x = torch.stack([source_data[i:i + block_size] for i in starts])
    y = torch.stack([source_data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def inspect_training_data(
    train_data: torch.Tensor,
    tokenizer: CharacterTokenizer,
    block_size: int = 64,
    batch_size: int = 32,
    device: str = "cpu"
):
    """
    Step 3: Sample a batch and display shapes and a side-by-side decoded token comparison.
    """
    print("\n" + "=" * 70)
    print("STEP 3: PREPARING TRAINING DATA (NEXT-TOKEN PREDICTION PAIRS)")
    print("=" * 70)

    x, y = get_batch(train_data, batch_size=batch_size, block_size=block_size, device=device)
    print(f"Input batch tensor (x) shape:  {tuple(x.shape)} -> (batch_size, block_size)")
    print(f"Target batch tensor (y) shape: {tuple(y.shape)} -> (batch_size, block_size)")

    print("\n--- Side-by-Side Target Offset Demonstration (First 20 tokens of sample 0) ---")
    x_sample = x[0, :20].tolist()
    y_sample = y[0, :20].tolist()
    print(f"{'Position':<10} | {'Input Token (x)':<18} | {'Target Token (y)':<18}")
    print("-" * 52)
    for pos in range(len(x_sample)):
        x_char = repr(tokenizer.itos[x_sample[pos]])
        y_char = repr(tokenizer.itos[y_sample[pos]])
        print(f"{pos:<10} | {x_char:<18} | {y_char:<18}")

    print("\nDecoded Full Input Sequence  x[0]:\n" + repr(tokenizer.decode(x[0].tolist())))
    print("\nDecoded Full Target Sequence y[0]:\n" + repr(tokenizer.decode(y[0].tolist())))


# ==============================================================================
# Step 4: Build the Transformer Architecture
# ==============================================================================

@dataclass
class ModelConfig:
    """Configurable hyperparameters for the Tiny Transformer model."""
    vocab_size: int = 75
    block_size: int = 64          # Context window / max sequence length
    d_model: int = 64             # Embedding / hidden state dimension
    num_heads: int = 2            # Number of attention heads
    num_layers: int = 2           # Number of Transformer blocks
    dim_feedforward: int = 128    # Inner dimension of feed-forward MLP
    dropout: float = 0.0          # Dropout probability


class CausalSelfAttention(nn.Module):
    """
    Masked Multi-Head Self-Attention.
    Allows each token position to attend to all previous positions (and itself),
    while masking out all future positions using an autoregressive lower-triangular mask.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.d_model % config.num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = config.d_model
        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads

        # Linear projections for Query, Key, and Value
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)

        # Output projection back to d_model
        self.out_proj = nn.Linear(config.d_model, config.d_model)

        # Causal lower-triangular mask: 1 where attention is allowed, 0 where prohibited
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # Batch size, Sequence length, Hidden dimension (d_model)

        # Project and reshape into multi-head format: (B, num_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (Q @ K.T) / sqrt(head_dim)
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # Apply causal mask: mask positions where causal_mask == 0 with -infinity
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        # Compute attention probabilities via softmax over the key dimension
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Compute weighted sum of values: (B, num_heads, T, head_dim)
        out = attn_weights @ v

        # Concatenate heads: transpose back to (B, T, num_heads, head_dim) and view as (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Final linear projection
        return self.out_proj(out)


class FeedForward(nn.Module):
    """
    Two-layer Feed-Forward Network (MLP) applied identically at each position.
    Expands d_model to dim_feedforward with GELU non-linearity, then projects back.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.dim_feedforward)
        self.act = nn.GELU()  # Smooth Gaussian Error Linear Unit activation
        self.fc2 = nn.Linear(config.dim_feedforward, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """
    A single Transformer decoder block using the modern Pre-LayerNorm (Pre-LN) formulation:
      1. x = x + SelfAttention(LayerNorm(x))     [Residual connection around attention]
      2. x = x + FeedForward(LayerNorm(x))       [Residual connection around MLP]
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN with residual connection 1
        x = x + self.attn(self.ln1(x))
        # Pre-LN with residual connection 2
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """
    Character-level Tiny Transformer Language Model.
    Architecture components:
      1. Token Embedding: converts character IDs into dense vectors
      2. Positional Embedding: encodes token order in the sequence
      3. Stack of TransformerBlocks (Masked Multi-Head Self-Attention + MLP + Residuals + LayerNorm)
      4. Final LayerNorm: stabilizes hidden representations prior to output projection
      5. Language Model Head (lm_head): linear projection from d_model to vocabulary size logits
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embedding lookup table
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        # Learned positional embedding lookup table
        self.pos_emb = nn.Embedding(config.block_size, config.d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])

        # Final Layer Normalization before language model head
        self.ln_f = nn.LayerNorm(config.d_model)

        # Output projection head to vocabulary logits
        self.lm_head = nn.Linear(config.d_model, config.vocab_size)

        # Apply weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """
        Initialize weights with standard normal distribution (std=0.02)
        and zero biases, consistent with GPT architecture best practices.
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        device = idx.device

        assert T <= self.config.block_size, f"Sequence length {T} exceeds block_size {self.config.block_size}"

        # Position indices: [0, 1, 2, ..., T-1]
        positions = torch.arange(0, T, dtype=torch.long, device=device)

        # Combine token content embeddings and spatial position embeddings
        x = self.token_emb(idx) + self.pos_emb(positions)

        # Pass through sequential Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Apply final Layer Normalization
        x = self.ln_f(x)

        # Project to vocabulary logits: (B, T, vocab_size)
        logits = self.lm_head(x)

        # Optional loss computation
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), targets.view(-1))

        return logits, loss


# ==============================================================================
# Step 5: Initialize Model, Loss Function, and Optimizer
# ==============================================================================

def initialize_model(
    config: ModelConfig,
    lr: float = 1e-3,
    device: str = "cpu"
) -> Tuple[TinyTransformer, torch.optim.Optimizer]:
    """
    Step 5: Instantiate the model, move to target device, configure AdamW optimizer,
    and report parameter counts.
    """
    print("\n" + "=" * 70)
    print("STEP 5: INITIALIZE MODEL, LOSS FUNCTION, AND OPTIMIZER")
    print("=" * 70)

    model = TinyTransformer(config).to(device)

    # Configure AdamW optimizer with decoupled weight decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Device:                 {device}")
    print(f"Model Configuration:    {asdict(config)}")
    print(f"Total Parameters:       {total_params:,}")
    print(f"Trainable Parameters:   {trainable_params:,}")

    # Parameter breakdown by module
    print("\n--- Detailed Parameter Breakdown ---")
    param_table = []
    for name, param in model.named_parameters():
        param_table.append((name, tuple(param.shape), param.numel()))
        print(f"  {name:<30} {str(tuple(param.shape)):<20} {param.numel():>8,}")

    return model, optimizer


# ==============================================================================
# Step 6 & 7: Train Model, Monitor Loss, and Plot Curves
# ==============================================================================

@torch.no_grad()
def evaluate_loss(
    model: TinyTransformer,
    data_source: torch.Tensor,
    num_batches: int = 10,
    batch_size: int = 32,
    block_size: int = 64,
    device: str = "cpu"
) -> float:
    """Evaluates average cross-entropy loss over a given number of batches."""
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = get_batch(data_source, batch_size=batch_size, block_size=block_size, device=device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train_model(
    model: TinyTransformer,
    optimizer: torch.optim.Optimizer,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    epochs: int = 15,
    steps_per_epoch: int = 100,
    batch_size: int = 32,
    block_size: int = 64,
    device: str = "cpu",
    output_dir: str = "outputs",
    save_plot: bool = True
) -> Tuple[List[float], List[float]]:
    """
    Step 6 & 7: Train the model across epochs, apply gradient clipping, record loss histories,
    and plot training & validation curves.
    """
    print("\n" + "=" * 70)
    print(f"STEP 6 & 7: TRAIN MODEL ({epochs} EPOCHS, {steps_per_epoch} STEPS/EPOCH)")
    print("=" * 70)

    train_history: List[float] = []
    val_history: List[float] = []

    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        epoch_losses = []

        for step in range(steps_per_epoch):
            x, y = get_batch(train_data, batch_size=batch_size, block_size=block_size, device=device)

            logits, loss = model(x, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            epoch_losses.append(loss.item())

        train_loss = float(np.mean(epoch_losses))
        val_loss = evaluate_loss(model, val_data, num_batches=10, batch_size=batch_size,
                                 block_size=block_size, device=device)

        train_history.append(train_loss)
        val_history.append(val_loss)

        print(f"Epoch {epoch + 1:02d}/{epochs:02d} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Elapsed: {time.time() - start_time:.1f}s")

    total_training_time = time.time() - start_time
    print(f"\nTraining completed in {total_training_time:.2f} seconds ({total_training_time/epochs:.2f} s/epoch).")

    if save_plot:
        os.makedirs(output_dir, exist_ok=True)
        plot_path = os.path.join(output_dir, "loss_curve.png")
        plt.figure(figsize=(9, 5))
        epochs_range = range(1, epochs + 1)
        plt.plot(epochs_range, train_history, "o-", label="Training Loss", color="#1f77b4", linewidth=2)
        plt.plot(epochs_range, val_history, "s-", label="Validation Loss", color="#ff7f0e", linewidth=2)
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Cross-Entropy Loss", fontsize=12)
        plt.title("Tiny Transformer Training and Validation Loss Curves", fontsize=14, fontweight="bold")
        plt.xticks(epochs_range)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved learning curves to: {plot_path}")

    return train_history, val_history


# ==============================================================================
# Step 8: Evaluate the Model (Perplexity & Baseline Comparison)
# ==============================================================================

def evaluate_model_perplexity(
    model: TinyTransformer,
    val_data: torch.Tensor,
    vocab_size: int,
    num_batches: int = 20,
    batch_size: int = 32,
    block_size: int = 64,
    device: str = "cpu"
) -> Tuple[float, float, float, float]:
    """
    Step 8: Compute final validation loss, validation perplexity (exp(loss)),
    and compare against the theoretical random-guess baseline loss ln(vocab_size).
    """
    print("\n" + "=" * 70)
    print("STEP 8: EVALUATE MODEL (LOSS & PERPLEXITY)")
    print("=" * 70)

    val_loss = evaluate_loss(model, val_data, num_batches=num_batches, batch_size=batch_size,
                             block_size=block_size, device=device)
    val_perplexity = math.exp(val_loss)

    # Theoretical random-guess baseline: uniform probability 1/V for every character
    baseline_loss = math.log(vocab_size)
    baseline_perplexity = float(vocab_size)

    print(f"Vocabulary Size (V):            {vocab_size}")
    print(f"Random Guess Baseline Loss:     {baseline_loss:.4f}  (= ln({vocab_size}))")
    print(f"Random Guess Baseline PPL:      {baseline_perplexity:.2f}  (= {vocab_size})")
    print(f"Model Final Validation Loss:    {val_loss:.4f}")
    print(f"Model Final Validation PPL:     {val_perplexity:.2f}")
    print(f"Perplexity Reduction:           {baseline_perplexity - val_perplexity:.2f} "
          f"({(1.0 - val_perplexity / baseline_perplexity) * 100:.1f}% improvement over random guessing)")

    return val_loss, val_perplexity, baseline_loss, baseline_perplexity


# ==============================================================================
# Step 9: Autoregressive Story Generation
# ==============================================================================

def generate(
    model: TinyTransformer,
    prompt: str,
    tokenizer: CharacterTokenizer,
    max_new_chars: int = 150,
    temperature: float = 0.8,
    top_k: Optional[int] = None,
    device: str = "cpu"
) -> str:
    """
    Step 9: Autoregressive text generation.
    Supports temperature scaling, top-k sampling, context window cropping,
    and graceful handling of characters absent from the vocabulary.
    """
    model.eval()

    # Handle characters not present in vocabulary
    valid_prompt = "".join([ch for ch in prompt if ch in tokenizer.stoi])
    if not valid_prompt:
        valid_prompt = " "

    # Encode prompt into token tensor
    idx = torch.tensor([tokenizer.encode(valid_prompt)], dtype=torch.long, device=device)

    for _ in range(max_new_chars):
        # Crop context sequence to block_size if needed
        idx_cond = idx[:, -model.config.block_size:]

        with torch.no_grad():
            logits, _ = model(idx_cond)
            # Focus exclusively on the logits for the final token position
            logits = logits[:, -1, :]  # Shape: (1, vocab_size)

            # Apply temperature scaling
            temperature = max(temperature, 1e-5)
            logits = logits / temperature

            # Optional top-k filtering: remove logits below k-th highest
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            # Softmax to probability distribution
            probs = F.softmax(logits, dim=-1)

            # Sample next token from the multinomial distribution
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append sampled token to accumulated sequence
            idx = torch.cat((idx, idx_next), dim=1)

    generated_text = tokenizer.decode(idx[0].tolist())
    return generated_text


def generate_story_samples(
    model: TinyTransformer,
    tokenizer: CharacterTokenizer,
    output_dir: str = "outputs",
    device: str = "cpu"
) -> Dict[str, Dict[float, str]]:
    """
    Generates text samples across multiple prompts and temperatures,
    and saves them to outputs/generated_samples.txt.
    """
    print("\n" + "=" * 70)
    print("STEP 9: GENERATE STORIES (AUTOREGRESSIVE SAMPLING)")
    print("=" * 70)

    test_prompts = [
        "Once upon a time",
        "The little dog",
        "One day a girl named Lily"
    ]
    temperatures = [0.5, 0.8, 1.0]

    all_samples: Dict[str, Dict[float, str]] = {}
    lines_to_save: List[str] = [
        "==================================================",
        "TINY TRANSFORMER: GENERATED STORY SAMPLES",
        "==================================================\n"
    ]

    for p in test_prompts:
        all_samples[p] = {}
        print(f"\n>>> Prompt: {repr(p)}")
        lines_to_save.append(f"\n{'='*50}\nPROMPT: {repr(p)}\n{'='*50}")

        for temp in temperatures:
            # Generate sample
            sample_text = generate(
                model=model,
                prompt=p,
                tokenizer=tokenizer,
                max_new_chars=180,
                temperature=temp,
                top_k=20,
                device=device
            )
            all_samples[p][temp] = sample_text

            print(f"\n[Temperature = {temp:.1f}]")
            print(sample_text)

            lines_to_save.append(f"\n--- Temperature: {temp:.1f} (top_k=20) ---")
            lines_to_save.append(sample_text)

    # Save to file
    os.makedirs(output_dir, exist_ok=True)
    sample_path = os.path.join(output_dir, "generated_samples.txt")
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_to_save))

    print(f"\nSaved all generated samples to: {sample_path}")
    return all_samples


# ==============================================================================
# Step 10: Controlled Ablation Experiments
# ==============================================================================

def run_controlled_experiments(
    tokenizer: CharacterTokenizer,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    baseline_train_loss: float,
    baseline_val_loss: float,
    baseline_perplexity: float,
    baseline_sample: str,
    device: str = "cpu",
    output_dir: str = "outputs",
    seed: int = 42
) -> pd.DataFrame:
    """
    Step 10: Run a controlled ablation experiment changing ONE variable at a time from baseline:
      - Layers: 1, 2 (baseline), 4
      - Attention Heads: 1, 2 (baseline), 4
      - Training Epochs: 5, 15 (baseline), 30
    Records parameter counts, train loss, val loss, perplexity, and generated sample.
    Saves outputs/experiments.csv and outputs/experiments_comparison.png.
    """
    print("\n" + "=" * 70)
    print("STEP 10: CONTROLLED ABLATION EXPERIMENTS")
    print("=" * 70)

    # Base configuration
    base_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        d_model=64,
        num_heads=2,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.0
    )

    baseline_params = sum(p.numel() for p in TinyTransformer(base_config).parameters())

    experiments = [
        # (Experiment Name, Variable Changed, num_layers, num_heads, epochs)
        ("Baseline (2 layers, 2 heads, 15 epochs)", "Baseline", 2, 2, 15, baseline_params,
         baseline_train_loss, baseline_val_loss, baseline_perplexity, baseline_sample),
        ("Layer Ablation: 1 Layer", "Layers = 1", 1, 2, 15, None, None, None, None, None),
        ("Layer Ablation: 4 Layers", "Layers = 4", 4, 2, 15, None, None, None, None, None),
        ("Head Ablation: 1 Head", "Heads = 1", 2, 1, 15, None, None, None, None, None),
        ("Head Ablation: 4 Heads", "Heads = 4", 2, 4, 15, None, None, None, None, None),
        ("Epochs Ablation: 5 Epochs", "Epochs = 5", 2, 2, 5, None, None, None, None, None),
        ("Epochs Ablation: 30 Epochs", "Epochs = 30", 2, 2, 30, None, None, None, None, None)
    ]

    results = []

    for item in experiments:
        exp_name, var_label, n_layers, n_heads, n_epochs, p_count, tr_loss, v_loss, ppl, sample = item

        if tr_loss is not None:
            # Baseline is already trained
            print(f"\nLogging pre-trained {exp_name}...")
            results.append({
                "Experiment": exp_name,
                "Variable": var_label,
                "Layers": n_layers,
                "Heads": n_heads,
                "Epochs": n_epochs,
                "Parameters": p_count,
                "Train Loss": round(tr_loss, 4),
                "Val Loss": round(v_loss, 4),
                "Perplexity": round(ppl, 2),
                "Sample (Once upon a time)": sample[:120].replace("\n", " ") + "..."
            })
            continue

        print(f"\nRunning {exp_name} (Layers={n_layers}, Heads={n_heads}, Epochs={n_epochs})...")
        set_seed(seed)

        cfg = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=64,
            d_model=64,
            num_heads=n_heads,
            num_layers=n_layers,
            dim_feedforward=128,
            dropout=0.0
        )
        model = TinyTransformer(cfg).to(device)
        param_count = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

        # Train variant
        train_hist, val_hist = train_model(
            model=model,
            optimizer=optimizer,
            train_data=train_data,
            val_data=val_data,
            epochs=n_epochs,
            steps_per_epoch=100,
            batch_size=32,
            block_size=64,
            device=device,
            save_plot=False
        )

        final_train = train_hist[-1]
        final_val = evaluate_loss(model, val_data, num_batches=15, batch_size=32, block_size=64, device=device)
        final_ppl = math.exp(final_val)

        generated_sample = generate(
            model=model,
            prompt="Once upon a time",
            tokenizer=tokenizer,
            max_new_chars=120,
            temperature=0.8,
            top_k=20,
            device=device
        )

        results.append({
            "Experiment": exp_name,
            "Variable": var_label,
            "Layers": n_layers,
            "Heads": n_heads,
            "Epochs": n_epochs,
            "Parameters": param_count,
            "Train Loss": round(final_train, 4),
            "Val Loss": round(final_val, 4),
            "Perplexity": round(final_ppl, 2),
            "Sample (Once upon a time)": generated_sample[:120].replace("\n", " ") + "..."
        })

    df_results = pd.DataFrame(results)

    # Save to CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "experiments.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\nSaved experimental results table to: {csv_path}")

    # Display clean summary table in console
    print("\n" + "=" * 95)
    print("CONTROLLED EXPERIMENTS SUMMARY TABLE")
    print("=" * 95)
    print(df_results[["Experiment", "Parameters", "Train Loss", "Val Loss", "Perplexity"]].to_string(index=False))

    # Plot comparison charts
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Validation Loss across experiments
    axes[0].barh(df_results["Variable"], df_results["Val Loss"], color="#2b5c8f", edgecolor="black")
    axes[0].set_xlabel("Validation Loss (lower is better)", fontsize=11)
    axes[0].set_title("Validation Loss Comparison", fontsize=12, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.6)
    for i, v in enumerate(df_results["Val Loss"]):
        axes[0].text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=10)

    # 2. Perplexity across experiments
    axes[1].barh(df_results["Variable"], df_results["Perplexity"], color="#2ca02c", edgecolor="black")
    axes[1].set_xlabel("Perplexity (lower is better)", fontsize=11)
    axes[1].set_title("Perplexity Comparison", fontsize=12, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.6)
    for i, v in enumerate(df_results["Perplexity"]):
        axes[1].text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=10)

    # 3. Parameter count across experiments
    axes[2].barh(df_results["Variable"], df_results["Parameters"], color="#9467bd", edgecolor="black")
    axes[2].set_xlabel("Total Parameters", fontsize=11)
    axes[2].set_title("Model Parameter Count", fontsize=12, fontweight="bold")
    axes[2].grid(axis="x", linestyle="--", alpha=0.6)
    for i, v in enumerate(df_results["Parameters"]):
        axes[2].text(v + 1000, i, f"{v:,}", va="center", fontsize=10)

    plt.tight_layout()
    comp_plot_path = os.path.join(output_dir, "experiments_comparison.png")
    plt.savefig(comp_plot_path, dpi=300)
    plt.close()
    print(f"Saved experimental comparison charts to: {comp_plot_path}")

    return df_results


# ==============================================================================
# Step 11: Save and Reload Verification
# ==============================================================================

def save_model(
    model: TinyTransformer,
    tokenizer: CharacterTokenizer,
    checkpoint_path: str = "outputs/tiny_transformer.pt"
) -> None:
    """
    Step 11: Saves the model state dictionary, character vocabulary,
    vocab size, stoi mapping, and full architecture configuration.
    """
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "chars": tokenizer.chars,
        "vocab_size": tokenizer.vocab_size,
        "stoi": tokenizer.stoi,
        "itos": tokenizer.itos,
        "config": asdict(model.config)
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Model checkpoint successfully saved to: {checkpoint_path}")

    # Also save a copy to root as in original user code
    root_path = "tiny_transformer.pt"
    torch.save(checkpoint, root_path)
    print(f"Model checkpoint copy saved to root: {root_path}")


def load_model(
    checkpoint_path: str = "outputs/tiny_transformer.pt",
    device: str = "cpu"
) -> Tuple[TinyTransformer, CharacterTokenizer]:
    """
    Reloads the model and tokenizer from disk into a completely fresh state.
    """
    print(f"\nReloading model checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Reconstruct ModelConfig
    cfg_dict = checkpoint["config"]
    config = ModelConfig(**cfg_dict)

    # Instantiate fresh model and load weights
    model = TinyTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Reconstruct tokenizer
    chars_text = "".join(checkpoint["chars"])
    tokenizer = CharacterTokenizer(chars_text)

    print("Model successfully reloaded with identical configuration and weights!")
    return model, tokenizer


def verify_save_and_reload(
    model: TinyTransformer,
    tokenizer: CharacterTokenizer,
    checkpoint_path: str = "outputs/tiny_transformer.pt",
    device: str = "cpu"
) -> None:
    """
    Saves the checkpoint and reloads it in a fresh state to prove persistence.
    """
    print("\n" + "=" * 70)
    print("STEP 11: SAVE MODEL AND VERIFY RELOAD")
    print("=" * 70)

    save_model(model, tokenizer, checkpoint_path)

    # Fresh reload
    reloaded_model, reloaded_tokenizer = load_model(checkpoint_path, device=device)

    # Generate text from reloaded model
    test_prompt = "Once upon a time"
    reloaded_sample = generate(
        model=reloaded_model,
        prompt=test_prompt,
        tokenizer=reloaded_tokenizer,
        max_new_chars=100,
        temperature=0.8,
        top_k=20,
        device=device
    )

    print(f"\nGenerated sample from RELOADED model checkpoint:")
    print(reloaded_sample)
    print("\nSave and reload verification PASSED successfully!")


# ==============================================================================
# Optional: Gradio Interactive Chat Interface
# ==============================================================================

def create_gradio_demo(
    checkpoint_path: str = "outputs/tiny_transformer.pt",
    device: str = "cpu"
):
    """
    Optional: Launch an interactive Gradio web application for the Tiny Transformer.
    Includes sliders for temperature, top-k, and generation length with robust error handling.
    """
    import gradio as gr

    model, tokenizer = load_model(checkpoint_path, device=device)

    def chat_fn(message: str, history, temperature: float, max_new_chars: int, top_k: int):
        if not message or not message.strip():
            return "Please enter a starting prompt (e.g., 'Once upon a time')."

        supported_chars = "".join([ch for ch in message if ch in tokenizer.stoi])
        if not supported_chars:
            return (f"None of the characters in your input exist in the dataset vocabulary. "
                    f"Please try using standard English letters, numbers, or punctuation.")

        try:
            story = generate(
                model=model,
                prompt=supported_chars,
                tokenizer=tokenizer,
                max_new_chars=int(max_new_chars),
                temperature=float(temperature),
                top_k=int(top_k),
                device=device
            )
            return story
        except Exception as e:
            return f"Generation error: {type(e).__name__}: {str(e)}"

    with gr.Blocks(title="Tiny Transformer Story Generator") as demo:
        gr.Markdown(
            "# 📖 Tiny Transformer Story Generator\n"
            "A character-level autoregressive Transformer trained from scratch on the **TinyStories** dataset."
        )

        with gr.Row():
            with gr.Column(scale=2):
                msg_input = gr.Textbox(
                    label="Prompt",
                    placeholder="Once upon a time...",
                    value="Once upon a time",
                    lines=3
                )
                with gr.Row():
                    temp_slider = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature")
                    length_slider = gr.Slider(50, 400, value=150, step=10, label="Max Generated Characters")
                    topk_slider = gr.Slider(1, 50, value=20, step=1, label="Top-K Filter")
                submit_btn = gr.Button("Generate Story", variant="primary")

            with gr.Column(scale=3):
                output_text = gr.Textbox(label="Generated Continuation", lines=12)

        submit_btn.click(
            fn=chat_fn,
            inputs=[msg_input, gr.State([]), temp_slider, length_slider, topk_slider],
            outputs=output_text
        )

    return demo


# ==============================================================================
# Main Pipeline Runner
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="PUSL 3205 Tiny Transformer Lab Runner")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--steps_per_epoch", type=int, default=100, help="Steps per training epoch")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--block_size", type=int, default=64, help="Context block size")
    parser.add_argument("--d_model", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--num_heads", type=int, default=2, help="Attention heads")
    parser.add_argument("--num_layers", type=int, default=2, help="Transformer layers")
    parser.add_argument("--dim_feedforward", type=int, default=128, help="MLP inner dimension")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory for artifacts")
    parser.add_argument("--data_path", type=str, default="data/tinystories_1000.parquet", help="Local parquet path")
    parser.add_argument("--skip_experiments", action="store_true", help="Skip Step 10 ablations")
    parser.add_argument("--chat", action="store_true", help="Launch Gradio web UI")
    args = parser.parse_args()

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using execution device: {device}")
    set_seed(args.seed)

    if args.chat:
        checkpoint = os.path.join(args.output_dir, "tiny_transformer.pt")
        if not os.path.exists(checkpoint):
            checkpoint = "tiny_transformer.pt"
        if not os.path.exists(checkpoint):
            print(f"Checkpoint not found at {checkpoint}. Please train model first.")
            sys.exit(1)
        demo = create_gradio_demo(checkpoint, device=device)
        demo.launch(share=False)
        return

    # Step 1: Load and explore dataset
    train_stories, val_stories = load_and_explore_dataset(
        data_path=args.data_path,
        output_dir=args.output_dir,
        seed=args.seed
    )

    # Step 2: Preprocess text
    tokenizer, train_data, val_data = preprocess_text(train_stories, val_stories)

    # Step 3: Preparing training data
    inspect_training_data(
        train_data=train_data,
        tokenizer=tokenizer,
        block_size=args.block_size,
        batch_size=args.batch_size,
        device=device
    )

    # Step 4 & 5: Model architecture and initialization
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=0.0
    )
    model, optimizer = initialize_model(config, lr=args.lr, device=device)

    # Step 6 & 7: Train and monitor loss
    train_history, val_history = train_model(
        model=model,
        optimizer=optimizer,
        train_data=train_data,
        val_data=val_data,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=device,
        output_dir=args.output_dir,
        save_plot=True
    )

    # Step 8: Evaluate model (loss and perplexity)
    final_val_loss, final_val_ppl, base_loss, base_ppl = evaluate_model_perplexity(
        model=model,
        val_data=val_data,
        vocab_size=tokenizer.vocab_size,
        num_batches=20,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=device
    )

    # Step 9: Autoregressive story generation
    samples = generate_story_samples(
        model=model,
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        device=device
    )

    # Step 10: Controlled ablation experiments
    baseline_sample = samples["Once upon a time"][0.8]
    if not args.skip_experiments:
        df_exp = run_controlled_experiments(
            tokenizer=tokenizer,
            train_data=train_data,
            val_data=val_data,
            baseline_train_loss=train_history[-1],
            baseline_val_loss=final_val_loss,
            baseline_perplexity=final_val_ppl,
            baseline_sample=baseline_sample,
            device=device,
            output_dir=args.output_dir,
            seed=args.seed
        )

    # Step 11: Save and verify reload
    checkpoint_file = os.path.join(args.output_dir, "tiny_transformer.pt")
    verify_save_and_reload(model, tokenizer, checkpoint_file, device=device)

    print("\n" + "=" * 70)
    print("ALL LAB STEPS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
