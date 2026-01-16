#!/usr/bin/env python3
"""
Fine-tune NeuroLLM on OpenAssistant-style conversations (JSONL).

JSONL format (one per line):
  {"text": "User: ...\nAssistant: ... | ..."}

Supports assistant-only loss (mask user tokens) and periodic eval.
"""

import os
import sys
import json
import time
import gc
import argparse
import random
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


def setup_device():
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
    if torch.cuda.is_available():
        print("Device: CUDA")
        return torch.device("cuda")
    print("Device: CPU")
    return torch.device("cpu")


class BPETokenizer:
    """BPE tokenizer using tiktoken (GPT-2)."""

    def __init__(self):
        if not HAS_TIKTOKEN:
            raise RuntimeError("tiktoken required: pip install tiktoken")
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab
        self.pad_id = self.enc.eot_token

    def encode(self, text: str, max_len: int = 512) -> List[int]:
        tokens = self.enc.encode(text, allowed_special=set())
        return tokens[:max_len]

    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        tokens = [t for t in tokens if t != self.pad_id]
        return self.enc.decode(tokens)

    def pad(self, tokens: List[int], length: int) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [self.pad_id] * (length - len(tokens))


def load_conversations(
    path: Path,
    max_samples: int,
    text_field: str,
    seed: int,
    shuffle: bool,
) -> List[str]:
    texts = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get(text_field, "")
            if text:
                texts.append(text)
            if max_samples and len(texts) >= max_samples:
                break

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(texts)
    return texts


def encode_with_mask(
    tokenizer: BPETokenizer,
    text: str,
    max_len: int,
    assistant_only: bool,
) -> Tuple[List[int], List[int]]:
    if not assistant_only:
        tokens = tokenizer.encode(text, max_len=max_len)
        tokens = tokenizer.pad(tokens, max_len)
        targets = tokens.copy()
        return tokens, targets

    tokens = []
    targets = []
    lines = text.split("\n")
    for i, line in enumerate(lines):
        segment = line
        if i < len(lines) - 1:
            segment = line + "\n"
        segment_tokens = tokenizer.encode(segment, max_len=max_len)

        if line.startswith("Assistant:"):
            prefix = "Assistant: "
            if not line.startswith(prefix):
                prefix = "Assistant:"
            prefix_len = len(tokenizer.encode(prefix, max_len=max_len))
            for j, tok in enumerate(segment_tokens):
                if j >= prefix_len:
                    targets.append(tok)
                else:
                    targets.append(-100)
        else:
            targets.extend([-100] * len(segment_tokens))

        tokens.extend(segment_tokens)
        if len(tokens) >= max_len:
            tokens = tokens[:max_len]
            targets = targets[:max_len]
            break

    if len(tokens) < max_len:
        pad_len = max_len - len(tokens)
        tokens += [tokenizer.pad_id] * pad_len
        targets += [-100] * pad_len

    return tokens, targets


class ConversationDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        tokenizer: BPETokenizer,
        max_len: int,
        assistant_only: bool,
    ):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.assistant_only = assistant_only

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens, targets = encode_with_mask(
            self.tokenizer,
            self.texts[idx],
            self.max_len,
            self.assistant_only,
        )
        inp = tokens[:-1]
        lbl = targets[1:]
        return {
            "input_ids": torch.tensor(inp, dtype=torch.long),
            "labels": torch.tensor(lbl, dtype=torch.long),
        }


def evaluate(model, dataloader, device, use_reasoning: bool = False) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            # Use reasoning layers if enabled
            logits = model(input_ids, force_symbolic=use_reasoning, force_causal=use_reasoning)
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            total_loss += loss.item()
            total_batches += 1
    model.train()
    return total_loss / max(1, total_batches)


def train(
    model,
    train_loader,
    val_loader,
    device,
    epochs: int,
    lr: float,
    eval_every: int,
    max_steps: int,
    warmup_steps: int = 100,
    patience: int = 3,
    grad_accum_steps: int = 4,
    dropout: float = 0.1,
    use_reasoning: bool = False,
):
    # Enable dropout for regularization
    model.train()
    
    if use_reasoning:
        print("  Reasoning layers: ENABLED (force_symbolic=True, force_causal=True)")
    
    for module in model.modules():
        if hasattr(module, 'dropout'):
            if hasattr(module.dropout, 'p'):
                module.dropout.p = dropout
    
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.1)  # Higher weight decay
    
    # Cosine annealing with warm restarts
    total_steps = len(train_loader) * epochs
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=len(train_loader), T_mult=2)
    
    # Early stopping tracking
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    
    step = 0
    accum_loss = 0.0
    
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        for batch_idx, batch in enumerate(train_loader):
            step += 1
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            model.reset_predictive_state()

            # Use reasoning layers if enabled
            logits = model(input_ids, force_symbolic=use_reasoning, force_causal=use_reasoning)
            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            
            # Gradient accumulation for effective larger batch
            loss = loss / grad_accum_steps
            loss.backward()
            accum_loss += loss.item()
            
            if step % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                if (step // grad_accum_steps) % 50 == 0:
                    current_lr = scheduler.get_last_lr()[0]
                    print(f"  Step {step} | Loss: {accum_loss:.4f} | LR: {current_lr:.2e}")
                accum_loss = 0.0

            if eval_every > 0 and val_loader and step % eval_every == 0:
                val_loss = evaluate(model, val_loader, device, use_reasoning=use_reasoning)
                ppl = torch.exp(torch.tensor(val_loss)).item()
                
                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    print(f"  Eval | Loss: {val_loss:.4f} | PPL: {ppl:.2f} | ✓ Best")
                else:
                    patience_counter += 1
                    print(f"  Eval | Loss: {val_loss:.4f} | PPL: {ppl:.2f} | No improvement ({patience_counter}/{patience})")
                    
                    if patience_counter >= patience:
                        print(f"\n  Early stopping triggered! Restoring best model.")
                        if best_state:
                            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                        return

            if max_steps and step >= max_steps:
                if best_state:
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                return

            if step % 200 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    
    # Restore best model at end of training
    if best_state:
        print(f"\nRestoring best model (val_loss: {best_val_loss:.4f})")
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})


def main():
    parser = argparse.ArgumentParser(description="Fine-tune NeuroLLM on OpenAssistant JSONL")
    parser.add_argument("--jsonl_path", type=str, required=True)
    parser.add_argument("--text_field", type=str, default="text")
    parser.add_argument("--output", type=str, default="neuro_openassistant.pt")
    parser.add_argument("--checkpoint", type=str, default="neuro_english.pt")
    parser.add_argument("--from_scratch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max_samples", type=int, default=100000)
    parser.add_argument("--val_split", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)  # Lower LR for fine-tuning
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--assistant_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_shuffle", action="store_true")
    parser.add_argument("--size", choices=["tiny", "small"], default="small")
    parser.add_argument("--use_reasoning", action="store_true", 
                        help="Enable symbolic and causal reasoning layers during training")
    args = parser.parse_args()

    device = setup_device()
    tokenizer = BPETokenizer()
    print(f"Tokenizer: BPE (vocab={tokenizer.vocab_size:,})")

    jsonl_path = Path(args.jsonl_path)
    texts = load_conversations(
        jsonl_path,
        max_samples=args.max_samples,
        text_field=args.text_field,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )
    if not texts:
        print(f"No samples loaded from {jsonl_path}")
        return

    split_idx = int(len(texts) * (1 - args.val_split))
    train_texts = texts[:split_idx]
    val_texts = texts[split_idx:] if split_idx < len(texts) else []
    print(f"Train: {len(train_texts)} | Val: {len(val_texts)}")

    train_dataset = ConversationDataset(
        train_texts,
        tokenizer,
        max_len=args.max_len,
        assistant_only=args.assistant_only,
    )
    val_dataset = ConversationDataset(
        val_texts,
        tokenizer,
        max_len=args.max_len,
        assistant_only=args.assistant_only,
    ) if val_texts else None

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0) if val_dataset else None

    if args.checkpoint and Path(args.checkpoint).exists() and not args.from_scratch:
        print(f"Loading from {args.checkpoint}")
        model = NeuroLLM.load(args.checkpoint, device)
    else:
        print(f"Creating NeuroLLM ({args.size})")
        model = NeuroLLM.create(vocab_size=tokenizer.vocab_size, size=args.size)

    model = model.to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        use_reasoning=args.use_reasoning,
    )

    model.save(args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
