#!/usr/bin/env python3
"""
Dense arithmetic evaluation for NeuroLLM checkpoints.

Supports: add, sub, mul, div (integer division if '/' is in tokenizer).
Reports exact accuracy, first-digit accuracy, and per-position accuracy.
"""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import ArithmeticTokenizer, greedy_generate, setup_device
from neurallm.models import NeuroLLM


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def sample_number(num_digits: int, allow_zero: bool = True) -> int:
    if num_digits <= 1:
        return random.randint(0 if allow_zero else 1, 9)
    low = 10 ** (num_digits - 1)
    high = (10 ** num_digits) - 1
    return random.randint(low, high)


def gen_add(digits: List[int]) -> Tuple[str, str]:
    a = sample_number(random.choice(digits))
    b = sample_number(random.choice(digits))
    return f"{a}+{b}=", str(a + b)


def gen_sub(digits: List[int], allow_negative: bool) -> Tuple[str, str]:
    a = sample_number(random.choice(digits))
    b = sample_number(random.choice(digits))
    if not allow_negative and a < b:
        a, b = b, a
    return f"{a}-{b}=", str(a - b)


def gen_mul(digits: List[int]) -> Tuple[str, str]:
    a = sample_number(random.choice(digits))
    b = sample_number(random.choice(digits))
    return f"{a}*{b}=", str(a * b)


def gen_div(digits: List[int], max_digits: int) -> Tuple[str, str]:
    max_tries = 200
    for _ in range(max_tries):
        a = sample_number(random.choice(digits))
        b = sample_number(random.choice(digits), allow_zero=False)
        if a % b == 0:
            return f"{a}/{b}=", str(a // b)
    # Fallback: construct divisible pair
    for _ in range(max_tries):
        q = sample_number(random.choice(digits))
        b = sample_number(random.choice(digits), allow_zero=False)
        a = q * b
        if len(str(a)) <= max_digits:
            return f"{a}/{b}=", str(q)
    # Last resort
    a, b = 1, 1
    return f"{a}/{b}=", "1"


def right_align_positions(expected: str, predicted: str) -> List[Tuple[str, str]]:
    exp = list(expected)
    pred = list(predicted)
    out = []
    i = len(exp) - 1
    j = len(pred) - 1
    while i >= 0 or j >= 0:
        out.append((exp[i] if i >= 0 else "", pred[j] if j >= 0 else ""))
        i -= 1
        j -= 1
    return out


def compute_metrics(expected: str, predicted: str, pos_stats: Dict[int, List[int]]):
    exact = int(predicted == expected)
    first = int(len(predicted) > 0 and len(expected) > 0 and predicted[0] == expected[0])
    aligned = right_align_positions(expected, predicted)
    for idx, (e, p) in enumerate(aligned):
        if idx not in pos_stats:
            pos_stats[idx] = [0, 0]
        pos_stats[idx][1] += 1
        if e != "" and p != "" and e == p:
            pos_stats[idx][0] += 1
    return exact, first


def load_model(tokenizer: ArithmeticTokenizer, ckpt: str, device: torch.device) -> NeuroLLM:
    checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
    config = {}
    if isinstance(checkpoint, dict):
        config = checkpoint.get("config", {})
    base_kwargs = {
        "vocab_size": config.get("vocab_size", tokenizer.vocab_size),
        "dim": config.get("dim", 128),
        "num_layers": config.get("num_layers", 2),
        "num_heads": config.get("num_heads", 4),
        "max_seq_len": config.get("max_seq_len", 256),
        "episodic_size": 0,
        "memory_slots": 0,
        "tie_weights": False,
        "use_biological_mlp": True,
        "use_standard_attention": False,
    }
    model = NeuroLLM(**base_kwargs).to(device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def eval_op(
    op: str,
    model: NeuroLLM,
    tokenizer: ArithmeticTokenizer,
    digits: List[int],
    samples: int,
    allow_negative_sub: bool,
    max_prompt_len: int,
):
    pos_stats: Dict[int, List[int]] = {}
    exact_count = 0
    first_count = 0
    sample_str = ""
    max_digits = max(digits) if digits else 1
    
    for i in range(samples):
        model.reset_predictive_state()
        if op == "add":
            prompt, answer = gen_add(digits)
        elif op == "sub":
            prompt, answer = gen_sub(digits, allow_negative_sub)
        elif op == "mul":
            prompt, answer = gen_mul(digits)
        elif op == "div":
            if "/" not in tokenizer.vocab:
                raise ValueError("Tokenizer does not include '/' token; retrain with '/' to eval division.")
            prompt, answer = gen_div(digits, max_digits)
        else:
            raise ValueError(f"Unknown op: {op}")
        
        if max_prompt_len and len(prompt) > max_prompt_len:
            continue
        
        p_ids = tokenizer.encode(prompt)
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=next(model.parameters()).device)
        gen_len = max(5, len(answer) + 1)
        gen_out = greedy_generate(model, p_tensor, max_new=gen_len, eos_id=tokenizer.eos_id)
        
        new_toks = gen_out[0][len(p_ids):].tolist()
        if tokenizer.eos_id in new_toks:
            new_toks = new_toks[:new_toks.index(tokenizer.eos_id)]
        pred = tokenizer.decode(new_toks)
        
        exact, first = compute_metrics(answer, pred, pos_stats)
        exact_count += exact
        first_count += first
        
        if i == 0:
            sample_str = f"{prompt}{pred} ({answer})"
    
    total = max(samples, 1)
    exact_acc = (exact_count / total) * 100
    first_acc = (first_count / total) * 100
    pos_acc = [pos_stats[i][0] / pos_stats[i][1] for i in sorted(pos_stats.keys())]
    return exact_acc, first_acc, pos_acc, sample_str


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ops", default="add,sub,mul")
    p.add_argument("--digits", default="1,2,3")
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--allow_negative_sub", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_prompt_len", type=int, default=0)
    args = p.parse_args()
    
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    tokenizer = ArithmeticTokenizer()
    device = setup_device()
    model = load_model(tokenizer, args.ckpt, device)
    
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    digits = parse_int_list(args.digits)
    
    print("=" * 70)
    print("ARITHMETIC EVAL (DENSE)")
    print("=" * 70)
    print(f"Device: {device} | Ops: {ops} | Digits: {digits} | Samples/op: {args.samples}")
    
    for op in ops:
        exact, first, pos_acc, sample = eval_op(
            op=op,
            model=model,
            tokenizer=tokenizer,
            digits=digits,
            samples=args.samples,
            allow_negative_sub=args.allow_negative_sub,
            max_prompt_len=args.max_prompt_len,
        )
        pos_str = " ".join(f"{i}:{acc*100:.1f}%" for i, acc in enumerate(pos_acc))
        print(f"\nOP: {op}")
        print(f"  Exact: {exact:.1f}% | First digit: {first:.1f}%")
        print(f"  Per-digit (right-aligned): {pos_str}")
        print(f"  Sample: {sample}")


if __name__ == "__main__":
    main()
