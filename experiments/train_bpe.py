#!/usr/bin/env python3
"""
Train NeuroLLM with BPE tokenizer and proper monitoring.

Features:
- BPE tokenization (tiktoken GPT-2)
- Token-based training budget
- Train/val split
- Loss curve tracking
- Gradient norm monitoring
- NaN/instability detection
"""

import os
import sys
import json
import time
import gc
import math
import re
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False
    print("Warning: tiktoken not installed. Run: pip install tiktoken")

DATA_DIR = Path(__file__).parent / "data"


def setup_device():
    """Setup device with MPS optimizations."""
    try:
        import torch_xla.core.xla_model as xm
        if os.environ.get("COLAB_TPU_ADDR") or os.environ.get("XRT_TPU_CONFIG") or os.environ.get("TPU_NAME"):
            print("Device: TPU (XLA)")
            return xm.xla_device()
    except ImportError:
        pass

    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        print("Device: Apple MPS")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Device: CUDA")
        return torch.device("cuda")
    print("Device: CPU")
    return torch.device("cpu")


def optimizer_step(optimizer, device):
    """Optimizer step with optional XLA support."""
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.optimizer_step(optimizer)
        xm.mark_step()
    else:
        optimizer.step()


_DIGIT_SPLIT_RE = re.compile(r'(?<=\d)(?=\d)')


def split_digits(text: str) -> str:
    """Insert spaces between consecutive digits to help math generalization."""
    return _DIGIT_SPLIT_RE.sub(' ', text)


class BPETokenizer:
    """BPE tokenizer using tiktoken (GPT-2)."""
    
    def __init__(self, digit_split: bool = False):
        if not HAS_TIKTOKEN:
            raise RuntimeError("tiktoken required: pip install tiktoken")
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab  # 50257
        self.pad_id = self.enc.eot_token
        self.eos_id = self.enc.eot_token
        self.digit_split = digit_split

    def _preprocess(self, text: str) -> str:
        if not self.digit_split:
            return text
        return split_digits(text)
    
    def encode(self, text: str, max_len: int = 512) -> List[int]:
        text = self._preprocess(text)
        tokens = self.enc.encode(text, allowed_special=set())
        return tokens[:max_len]
    
    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return self.enc.decode(tokens)
    
    def pad(self, tokens: List[int], length: int) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [self.pad_id] * (length - len(tokens))


class TokenDataset(Dataset):
    """Dataset that returns token sequences."""
    
    def __init__(self, all_tokens: List[int], seq_len: int = 256):
        self.tokens = all_tokens
        self.seq_len = seq_len
        # Number of complete sequences we can form
        self.num_sequences = max(1, len(all_tokens) // seq_len - 1)
    
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = self.tokens[start:end]
        
        # Pad if needed
        if len(chunk) < self.seq_len + 1:
            chunk = chunk + [0] * (self.seq_len + 1 - len(chunk))
        
        return {
            'input_ids': torch.tensor(chunk[:-1], dtype=torch.long),
            'labels': torch.tensor(chunk[1:], dtype=torch.long),
        }


def load_and_tokenize(tokenizer: BPETokenizer, max_tokens: int = 10_000_000) -> Tuple[List[int], List[int]]:
    """Load TinyStories and tokenize, return train/val splits."""
    path = DATA_DIR / "tinystories.txt"
    if not path.exists():
        print(f"Error: {path} not found")
        return [], []
    
    print(f"Loading and tokenizing TinyStories...")
    with open(path, 'r', errors='ignore') as f:
        content = f.read()
    
    stories = [s.strip() for s in content.split('---STORY---') if s.strip()]
    print(f"Found {len(stories)} stories")
    
    # Tokenize all stories until we reach budget
    all_tokens = []
    for i, story in enumerate(stories):
        tokens = tokenizer.encode(story + " ")
        all_tokens.extend(tokens)
        
        if len(all_tokens) >= max_tokens:
            all_tokens = all_tokens[:max_tokens]
            break
        
        if (i + 1) % 1000 == 0:
            print(f"  Tokenized {i+1} stories, {len(all_tokens):,} tokens")
    
    print(f"Total tokens: {len(all_tokens):,}")
    
    # Split 90/10
    split_idx = int(len(all_tokens) * 0.9)
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]
    
    print(f"Train: {len(train_tokens):,} tokens")
    print(f"Val: {len(val_tokens):,} tokens")
    
    return train_tokens, val_tokens


class TrainingTracker:
    """Track training metrics."""
    
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.grad_norms = []
        self.steps = []
        self.val_steps = []
        self.warnings = []
        self.start_time = time.time()
    
    def log_train(self, step: int, loss: float, grad_norm: float):
        self.steps.append(step)
        self.train_losses.append(loss)
        self.grad_norms.append(grad_norm)
        
        # Check for instability
        if math.isnan(loss) or math.isinf(loss):
            self.warnings.append(f"Step {step}: NaN/Inf loss!")
        if grad_norm > 100:
            self.warnings.append(f"Step {step}: Gradient spike ({grad_norm:.1f})")
    
    def log_val(self, step: int, val_loss: float):
        self.val_steps.append(step)
        self.val_losses.append(val_loss)
    
    def save(self, path: str):
        data = {
            'steps': self.steps,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_steps': self.val_steps,
            'grad_norms': self.grad_norms,
            'warnings': self.warnings,
            'duration_seconds': time.time() - self.start_time,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def print_summary(self):
        print(f"\n{'='*50}")
        print(f"  TRAINING SUMMARY")
        print(f"{'='*50}")
        print(f"  Total steps: {len(self.steps)}")
        print(f"  Final train loss: {self.train_losses[-1]:.4f}")
        if self.val_losses:
            print(f"  Final val loss: {self.val_losses[-1]:.4f}")
        print(f"  Avg grad norm: {sum(self.grad_norms)/len(self.grad_norms):.2f}")
        print(f"  Max grad norm: {max(self.grad_norms):.2f}")
        print(f"  Warnings: {len(self.warnings)}")
        for w in self.warnings[-5:]:
            print(f"    - {w}")
        print(f"{'='*50}")


def evaluate_val(model, val_loader, device) -> float:
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    total_batches = 0
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                labels.reshape(-1),
                ignore_index=0,
            )
            
            total_loss += loss.item()
            total_batches += 1
            
            if total_batches >= 20:  # Quick eval
                break
    
    model.train()
    return total_loss / max(1, total_batches)


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    tracker: TrainingTracker,
    max_steps: int = None,
    val_every: int = 500,
    log_every: int = 100,
):
    """Training loop with monitoring."""
    model.train()
    step = 0
    
    for epoch in range(100):  # Max epochs, will break on step limit
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                labels.reshape(-1),
                ignore_index=0,
            )
            
            # Check for NaN
            if torch.isnan(loss):
                print(f"WARNING: NaN loss at step {step}!")
                tracker.log_train(step, float('nan'), 0.0)
                continue
            
            # Backward
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer_step(optimizer, device)
            
            # Log
            tracker.log_train(step, loss.item(), grad_norm.item())
            
            # Print progress
            if step % log_every == 0:
                print(f"  Step {step:5d} | Loss: {loss.item():.4f} | Grad: {grad_norm.item():.2f}")
            
            # Validation
            if step > 0 and step % val_every == 0:
                val_loss = evaluate_val(model, val_loader, device)
                tracker.log_val(step, val_loss)
                print(f"  Step {step:5d} | Val Loss: {val_loss:.4f}")
            
            # Memory management
            if step % 100 == 0:
                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            
            step += 1
            if max_steps and step >= max_steps:
                return


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Pre-train NeuroLLM with BPE tokenizer on TinyStories")
    parser.add_argument("--tokens", "--max_tokens", type=int, default=10_000_000, help="Token budget", dest="tokens")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--size", default="tiny", choices=["tiny", "small", "medium"])
    parser.add_argument("--checkpoint", default=None, help="Load from existing checkpoint")
    parser.add_argument("--output", default="neuro_bpe.pt", help="Output checkpoint path")
    parser.add_argument(
        "--digit_split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split digit sequences for math-friendly BPE",
    )
    args = parser.parse_args()
    
    device = setup_device()
    
    # Tokenizer
    print("\nInitializing BPE tokenizer...")
    tokenizer = BPETokenizer(digit_split=args.digit_split)
    print(f"Vocab size: {tokenizer.vocab_size:,}")
    
    # Load data
    train_tokens, val_tokens = load_and_tokenize(tokenizer, args.tokens)
    
    if not train_tokens:
        print("No training data!")
        return
    
    # Datasets
    train_dataset = TokenDataset(train_tokens, args.seq_len)
    val_dataset = TokenDataset(val_tokens, args.seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Model
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"\nLoading NeuroLLM from {args.checkpoint}...")
        model = NeuroLLM.load(args.checkpoint, device)
    else:
        print(f"\nCreating NeuroLLM ({args.size})...")
        model = NeuroLLM.create(vocab_size=tokenizer.vocab_size, size=args.size)
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # Tracker
    tracker = TrainingTracker()
    
    # Calculate steps
    tokens_per_batch = args.batch_size * args.seq_len
    total_steps = len(train_tokens) // tokens_per_batch
    print(f"\nTotal training steps: {total_steps}")
    
    # Train
    print(f"\n{'='*50}")
    print(f"  TRAINING START")
    print(f"{'='*50}")
    
    train(
        model, train_loader, val_loader, optimizer, device, tracker,
        max_steps=total_steps,
        val_every=500,
        log_every=100,
    )
    
    # Final validation
    final_val_loss = evaluate_val(model, val_loader, device)
    tracker.log_val(total_steps, final_val_loss)
    
    # Save
    model.save(args.output)
    print(f"\nModel saved to {args.output}")
    
    # Save metrics
    tracker.save("training_metrics.json")
    print("Metrics saved to training_metrics.json")
    
    # Summary
    tracker.print_summary()
    
    # Generate sample
    print(f"\n{'='*50}")
    print("  SAMPLE GENERATION")
    print(f"{'='*50}")
    model.eval()
    prompt = "Once upon a time"
    tokens = tokenizer.encode(prompt)
    input_ids = torch.tensor([tokens], device=device)
    
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=50,
            temperature=0.8,
            do_hebbian=False,
        )
    
    generated = tokenizer.decode(output[0])
    print(f"Prompt: {prompt}")
    print(f"Output: {generated}")


if __name__ == "__main__":
    main()
