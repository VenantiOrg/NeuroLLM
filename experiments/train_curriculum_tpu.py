#!/usr/bin/env python3
"""
TPU-Optimized Curriculum Training for Kaggle TPU v5e-8.

Run in Kaggle notebook:
```
# Install PyTorch-XLA
!pip install torch_xla

# Run training
!python train_curriculum_tpu.py --steps_per_stage 500
```
"""

import os
import sys
import argparse
import random
import time
import gc
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler

# Try to import TPU libraries
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as pl
    import torch_xla.distributed.xla_multiprocessing as xmp
    import torch_xla.utils.serialization as xser
    HAS_XLA = True
except ImportError:
    HAS_XLA = False
    print("Warning: torch_xla not available, will use GPU/CPU")

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


# ============================================================
# DEVICE SETUP
# ============================================================

def get_device():
    """Get the appropriate device (TPU, GPU, or CPU)."""
    if HAS_XLA:
        return xm.xla_device()
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def get_world_size():
    """Get number of TPU cores or 1 for single device."""
    if HAS_XLA:
        return xm.xrt_world_size()
    return 1


def get_rank():
    """Get current core rank."""
    if HAS_XLA:
        return xm.get_ordinal()
    return 0


def master_print(*args, **kwargs):
    """Print only on master process."""
    if HAS_XLA:
        xm.master_print(*args, **kwargs)
    else:
        print(*args, **kwargs)


# ============================================================
# TOKENIZER
# ============================================================

class BPETokenizer:
    """BPE tokenizer using tiktoken (GPT-2)."""
    
    def __init__(self, digit_split: bool = True):
        if not HAS_TIKTOKEN:
            raise RuntimeError("tiktoken required: pip install tiktoken")
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab
        self.pad_id = self.enc.eot_token
        self.eos_id = self.enc.eot_token
        self.digit_split = digit_split
    
    def _preprocess(self, text: str) -> str:
        if not self.digit_split:
            return text
        import re
        return re.sub(r'(?<=\d)(?=\d)', ' ', text)
    
    def encode(self, text: str, max_len: int = 512) -> List[int]:
        text = self._preprocess(text)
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


# ============================================================
# CURRICULUM STAGES
# ============================================================

STAGES = [
    "1digit_add",
    "1digit_sub",
    "2digit_nocarry",
    "2digit_add",
    "2digit_sub",
    "3digit_add",
    "3digit_mixed",
    "word_simple",
    "gsm8k_style",
]


def generate_problem(stage: str, ops: List[str] = None) -> Tuple[str, str, str]:
    """Generate a problem for the given stage."""
    ops = ops or ["+", "-"]
    
    if stage == "1digit_add":
        a, b = random.randint(0, 9), random.randint(0, 9)
        answer = a + b
        prompt = f"{a}+{b}="
        
    elif stage == "1digit_sub":
        a = random.randint(0, 9)
        b = random.randint(0, a)
        answer = a - b
        prompt = f"{a}-{b}="
        
    elif stage == "2digit_nocarry":
        a_ones, b_ones = random.randint(0, 4), random.randint(0, 4)
        a_tens, b_tens = random.randint(1, 4), random.randint(1, 4)
        a, b = a_tens * 10 + a_ones, b_tens * 10 + b_ones
        answer = a + b
        prompt = f"{a}+{b}="
        
    elif stage == "2digit_add":
        a, b = random.randint(10, 99), random.randint(10, 99)
        answer = a + b
        prompt = f"{a}+{b}="
        
    elif stage == "2digit_sub":
        a = random.randint(10, 99)
        b = random.randint(10, min(99, a))
        answer = a - b
        prompt = f"{a}-{b}="
        
    elif stage == "3digit_add":
        a, b = random.randint(100, 999), random.randint(100, 999)
        answer = a + b
        prompt = f"{a}+{b}="
        
    elif stage == "3digit_mixed":
        op = random.choice(["+", "-"])
        a, b = random.randint(100, 999), random.randint(100, 999)
        if op == "-" and a < b:
            a, b = b, a
        answer = a + b if op == "+" else a - b
        prompt = f"{a}{op}{b}="
        
    elif stage == "word_simple":
        templates = [
            ("Alice has {a} apples. Bob gives her {b} more. How many?", "+"),
            ("There are {a} birds. {b} fly away. How many left?", "-"),
        ]
        template, op = random.choice(templates)
        a = random.randint(10, 99)
        b = random.randint(10, min(99, a) if op == "-" else 99)
        answer = a + b if op == "+" else a - b
        prompt = f"Q: {template.format(a=a, b=b)}\nA:"
        
    elif stage == "gsm8k_style":
        templates = [
            ("Alice has {a} apples. She buys {b} more, then gets {c}. Total?",
             lambda a, b, c: a + b + c),
            ("Store has {a} items. Gets {b}, sells {c}. How many?",
             lambda a, b, c: a + b - c),
        ]
        template, calc = random.choice(templates)
        a, b, c = random.randint(5, 20), random.randint(5, 20), random.randint(5, 15)
        answer = calc(a, b, c)
        prompt = f"Q: {template.format(a=a, b=b, c=c)}\nA:"
    else:
        op = random.choice(ops)
        a, b = random.randint(1, 100), random.randint(1, 100)
        if op == "-" and a < b:
            a, b = b, a
        answer = a + b if op == "+" else a - b
        prompt = f"{a}{op}{b}="
    
    # Space before answer for BPE token alignment
    full_text = f"{prompt} {answer}|"
    return prompt, str(answer), full_text


# ============================================================
# DATASET
# ============================================================

class CurriculumDataset(Dataset):
    """On-the-fly curriculum dataset for TPU efficiency."""
    
    def __init__(self, tokenizer, stage: str, size: int = 10000, max_len: int = 64):
        self.tokenizer = tokenizer
        self.stage = stage
        self.size = size
        self.max_len = max_len
        
        # Pre-generate for consistency within epoch
        self.data = [self._generate_sample() for _ in range(size)]
    
    def _generate_sample(self):
        prompt, answer, full_text = generate_problem(self.stage)
        tokens = self.tokenizer.encode(full_text, self.max_len)
        tokens = self.tokenizer.pad(tokens, self.max_len)
        
        inp = tokens[:-1]
        lbl = tokens[1:]
        
        # Answer-only masking
        prompt_tokens = self.tokenizer.encode(prompt, self.max_len)
        split_idx = len(prompt_tokens)
        
        masked_lbl = []
        for j, token in enumerate(lbl):
            if j < split_idx or token == self.tokenizer.pad_id:
                masked_lbl.append(-100)
            else:
                masked_lbl.append(token)
        
        return torch.tensor(inp, dtype=torch.long), torch.tensor(masked_lbl, dtype=torch.long)
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return self.data[idx]


# ============================================================
# TRAINING
# ============================================================

def train_stage_tpu(
    model,
    tokenizer,
    device,
    stage: str,
    steps: int = 500,
    batch_size: int = 128,  # Per core, 8 cores = 1024 total
    lr: float = 1e-3,
    eval_every: int = 100,
    target_acc: float = 70.0,
):
    """Train on a stage with TPU optimizations."""
    from torch.optim import AdamW
    
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Dataset size = steps * batch_size * world_size
    world_size = get_world_size()
    dataset_size = steps * batch_size * world_size
    
    dataset = CurriculumDataset(tokenizer, stage, size=dataset_size, max_len=64)
    
    if HAS_XLA:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=get_rank(),
            shuffle=True,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
        # Wrap with ParallelLoader for TPU efficiency
        para_loader = pl.ParallelLoader(dataloader, [device]).per_device_loader(device)
    else:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        para_loader = dataloader
    
    master_print(f"\n  Stage: {stage} | Steps: {steps} | Batch: {batch_size}x{world_size}={batch_size*world_size}")
    
    model.train()
    step = 0
    total_loss = 0
    
    for inp, lbl in para_loader:
        if step >= steps:
            break
        
        inp = inp.to(device)
        lbl = lbl.to(device)
        
        model.reset_predictive_state()
        optimizer.zero_grad()
        
        logits = model(inp)
        loss = F.cross_entropy(
            logits.reshape(-1, model.vocab_size),
            lbl.reshape(-1),
            ignore_index=-100,
        )
        
        loss.backward()
        
        # TPU-compatible gradient clipping
        if HAS_XLA:
            xm.optimizer_step(optimizer)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        total_loss += loss.item()
        step += 1
        
        if step % 50 == 0:
            avg_loss = total_loss / step
            master_print(f"    Step {step}/{steps} | Loss: {avg_loss:.4f}")
        
        if step % eval_every == 0:
            acc = evaluate_stage(model, tokenizer, device, stage, n_samples=30)
            master_print(f"    Step {step}/{steps} | Acc: {acc:.1f}%")
            
            if acc >= target_acc:
                master_print(f"    ✓ Target reached! ({acc:.1f}%)")
                return acc
    
    # Final eval
    final_acc = evaluate_stage(model, tokenizer, device, stage, n_samples=50)
    master_print(f"    Final Acc: {final_acc:.1f}%")
    return final_acc


def evaluate_stage(model, tokenizer, device, stage: str, n_samples: int = 30) -> float:
    """Evaluate accuracy on a stage."""
    model.eval()
    correct = 0
    samples = []
    
    for i in range(n_samples):
        prompt, gold, _ = generate_problem(stage)
        prompt_tokens = tokenizer.encode(prompt, 64)
        input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
        
        # Greedy generate
        model.reset_predictive_state()
        curr_ids = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(10):
                logits = model(curr_ids)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                curr_ids = torch.cat([curr_ids, next_token], dim=1)
        
        new_tokens = curr_ids[0, len(prompt_tokens):].tolist()
        pred_raw = tokenizer.decode(new_tokens)
        
        if '|' in pred_raw:
            pred_raw = pred_raw[:pred_raw.index('|')]
        
        pred_digits = ''.join(c for c in pred_raw if c.isdigit() or c == '-')
        
        is_correct = (pred_digits == gold)
        if is_correct:
            correct += 1
        
        # Store first 3 samples for debug
        if i < 3:
            samples.append({
                "prompt": prompt,
                "gold": gold,
                "pred": pred_digits,
                "correct": is_correct,
            })
    
    model.train()
    
    # Print debug samples
    master_print("    [EVAL] Samples:")
    for s in samples:
        status = "✓" if s["correct"] else "✗"
        master_print(f"      {status} {s['prompt']} -> {s['pred']} (gold: {s['gold']})")
    
    return correct / n_samples * 100


# ============================================================
# MAIN
# ============================================================

def _train_fn(rank, args):
    """Training function for each TPU core."""
    device = get_device()
    
    master_print(f"Device: {device}, World size: {get_world_size()}")
    
    tokenizer = BPETokenizer(digit_split=True)
    master_print(f"Tokenizer: BPE (vocab={tokenizer.vocab_size:,})")
    
    # Create or load model
    if args.checkpoint and Path(args.checkpoint).exists():
        master_print(f"Loading from {args.checkpoint}")
        if HAS_XLA:
            state = xser.load(args.checkpoint)
            model = NeuroLLM.create(vocab_size=tokenizer.vocab_size, size=args.size)
            model.load_state_dict(state)
        else:
            model = NeuroLLM.load(args.checkpoint, device)
    else:
        master_print(f"Creating NeuroLLM ({args.size})")
        model = NeuroLLM.create(vocab_size=tokenizer.vocab_size, size=args.size)
    
    model = model.to(device)
    
    params = sum(p.numel() for p in model.parameters())
    master_print(f"Parameters: {params:,}")
    
    master_print("\n" + "=" * 60)
    master_print("  TPU CURRICULUM TRAINING")
    master_print("=" * 60)
    
    results = {}
    
    for i, stage in enumerate(STAGES):
        if i < args.start_stage:
            continue
        
        master_print(f"\n{'=' * 50}")
        master_print(f"  STAGE {i+1}/{len(STAGES)}: {stage.upper()}")
        master_print(f"{'=' * 50}")
        
        acc = train_stage_tpu(
            model=model,
            tokenizer=tokenizer,
            device=device,
            stage=stage,
            steps=args.steps_per_stage,
            batch_size=args.batch_size,
            lr=args.lr,
            eval_every=args.eval_every,
            target_acc=args.target_acc,
        )
        
        results[stage] = acc
        
        # Save checkpoint (master only)
        if get_rank() == 0:
            if HAS_XLA:
                xser.save(model.state_dict(), args.output, master_only=True)
            else:
                model.save(args.output)
            master_print(f"  Saved to {args.output}")
    
    master_print("\n" + "=" * 60)
    master_print("  CURRICULUM COMPLETE")
    master_print("=" * 60)
    for stage, acc in results.items():
        status = "✓" if acc >= args.target_acc else "✗"
        master_print(f"  {status} {stage}: {acc:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="TPU Curriculum Training")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default="neuro_curriculum_tpu.pt")
    parser.add_argument("--steps_per_stage", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=128, help="Per TPU core")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target_acc", type=float, default=70.0)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--start_stage", type=int, default=0)
    parser.add_argument("--size", choices=["tiny", "small"], default="small")
    args = parser.parse_args()
    
    if HAS_XLA:
        # Spawn across all TPU cores
        xmp.spawn(_train_fn, args=(args,), nprocs=8, start_method='fork')
    else:
        # Single device training
        _train_fn(0, args)


if __name__ == "__main__":
    main()
