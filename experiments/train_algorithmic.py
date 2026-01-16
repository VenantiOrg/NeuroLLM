#!/usr/bin/env python3
"""
Algorithmic Reasoning Training v5 (Refined).

Key Improvements:
1. EOS Support: Train with <eos> and stop on it.
2. Curriculum: 1-digit -> 2-digit No Carry -> 2-digit Full.
3. Balanced Sampling: Sample by sum buckets to avoid '1' bias.
4. Granular Metrics: First-digit acc, Per-position acc.
5. Stability: Warmup + Gradient Clipping.
"""

import os
import sys
import random
import time
import re
import gc
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM


def setup_device():
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================
# 1. CONTIGUOUS TOKENIZER
# ============================================================

class ArithmeticTokenizer:
    def __init__(self):
        # Define tokens in order
        tokens = [
            '<pad>', '<eos>', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            '+', '-', '*', '/', '=', '<', '>', ',', '[', ']', '(', ')', '?',
            't', 'r', 'u', 'e', 'f', 'a', 'l', 's', 'v', 'i', 'd', 'n'
        ]
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.vocab_size = len(tokens)
        self.pad_id = self.vocab['<pad>']
        self.eos_id = self.vocab['<eos>']
        self.eq_id = self.vocab['=']
    
    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        res = []
        text = text.lower()
        i = 0
        while i < len(text):
            # Check for multi-character special tokens first
            matched = False
            for token in ['<eos>', '<pad>']:  # Special multi-char tokens
                if text[i:].startswith(token):
                    res.append(self.vocab[token])
                    i += len(token)
                    matched = True
                    break
            if not matched:
                c = text[i]
                if c in self.vocab:
                    res.append(self.vocab[c])
                i += 1
        if max_len is not None:
            if len(res) > max_len:
                res = res[:max_len]
        return res
    
    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return ''.join(self.id_to_token.get(t, '') for t in tokens if t != self.pad_id and t != self.eos_id)


# ============================================================
# 2. GENERATORS & SAMPLING
# ============================================================

def gen_add_1digit() -> Tuple[str, str]:
    """1-digit addition (0-9 + 0-9)."""
    a = random.randint(0, 9)
    b = random.randint(0, 9)
    return f"{a}+{b}=", str(a + b)

def gen_add_2digit_nocarry() -> Tuple[str, str]:
    """2-digit addition, NO CARRY (ones<10, tens<10)."""
    # a_ones + b_ones <= 9
    a_ones = random.randint(0, 9)
    b_ones = random.randint(0, 9 - a_ones)
    # a_tens + b_tens <= 9 (usually) or can sum to >9 for result >100?
    # Let's keep it simple: no carry at all implies each digit sums <10? 
    # Or just "no carry from ones to tens"?
    # User said "ones add < 10 AND tens add < 10". So result is always 2 digits (or <200 if tens add >9? No, tens add <10 means <100).
    # Ah, if tens add < 10, then result is < 100.
    a_tens = random.randint(1, 8)
    b_tens = random.randint(1, 9 - a_tens)
    
    a = a_tens*10 + a_ones
    b = b_tens*10 + b_ones
    return f"{a}+{b}=", str(a + b)

def gen_add_2digit_mixed() -> Tuple[str, str]:
    """2-digit addition, balanced by sum bucket."""
    # Buckets: 10-19, 20-29, ... 180-199
    # This ensures we don't oversample '1' as leading digit (though for >100 it's always 1).
    # Actually, for 2-digit sums (10-198):
    # 100-198 start with 1.
    # 10-99 start with 1..9.
    # To balance: pick a target sum range first.
    
    # 50% chance: sum < 100 (starts with 1..9)
    # 50% chance: sum >= 100 (starts with 1)
    
    if random.random() < 0.5:
        # Target < 100
        target = random.randint(20, 99)
    else:
        # Target >= 100
        target = random.randint(100, 198)
        
    # Now decompose target = a + b
    # a, b must be 2-digit (10-99)
    # min_a = max(10, target - 99)
    # max_a = min(99, target - 10)
    
    min_a = max(10, target - 99)
    max_a = min(99, target - 10)
    
    if min_a > max_a: return gen_add_2digit_mixed() # Retry
    
    a = random.randint(min_a, max_a)
    b = target - a
    
    return f"{a}+{b}=", str(a + b)

def gen_add_3digit_mixed() -> Tuple[str, str]:
    """3-digit addition, balanced by sum bucket."""
    # Sums range: 200-1998
    if random.random() < 0.5:
        target = random.randint(200, 999)
    else:
        target = random.randint(1000, 1998)
    
    min_a = max(100, target - 999)
    max_a = min(999, target - 100)
    
    if min_a > max_a:
        return gen_add_3digit_mixed()
    
    a = random.randint(min_a, max_a)
    b = target - a
    
    return f"{a}+{b}=", str(a + b)

def sample_number(num_digits: int, allow_zero: bool = True) -> int:
    if num_digits <= 1:
        return random.randint(0 if allow_zero else 1, 9)
    low = 10 ** (num_digits - 1)
    high = (10 ** num_digits) - 1
    return random.randint(low, high)

def gen_sub_generic(digits: List[int], allow_negative: bool) -> Tuple[str, str]:
    a = sample_number(random.choice(digits))
    b = sample_number(random.choice(digits))
    if not allow_negative and a < b:
        a, b = b, a
    return f"{a}-{b}=", str(a - b)

def gen_mul_generic(digits: List[int]) -> Tuple[str, str]:
    a = sample_number(random.choice(digits))
    b = sample_number(random.choice(digits))
    return f"{a}*{b}=", str(a * b)

def gen_div_generic(digits: List[int], max_prompt_len: int) -> Tuple[str, str]:
    max_tries = 200
    for _ in range(max_tries):
        a = sample_number(random.choice(digits))
        b = sample_number(random.choice(digits), allow_zero=False)
        if a % b == 0:
            prompt = f"{a}/{b}="
            if len(prompt) <= max_prompt_len:
                return prompt, str(a // b)
    # Fallback: construct divisible pair
    for _ in range(max_tries):
        q = sample_number(random.choice(digits))
        b = sample_number(random.choice(digits), allow_zero=False)
        a = q * b
        prompt = f"{a}/{b}="
        if len(prompt) <= max_prompt_len:
            return prompt, str(q)
    return "1/1=", "1"

# ============================================================
# 3. BATCH GENERATION
# ============================================================

def generate_batch(
    tokenizer,
    batch_size: int,
    stage: str,
    ops: List[str],
    allow_negative_sub: bool,
    max_len: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inputs = []
    targets = []
    
    stage_digits = {
        '1digit': [1],
        'nocarry': [2],
        'mixed': [2],
        '3digit': [3],
    }
    digits = stage_digits.get(stage, [2])
    
    for _ in range(batch_size):
        op = random.choice(ops)
        tokens = []
        prompt = ""
        answer = ""
        for _ in range(10):
            if op == 'add':
                if stage == '1digit':
                    prompt, answer = gen_add_1digit()
                elif stage == 'nocarry':
                    prompt, answer = gen_add_2digit_nocarry()
                elif stage == '3digit':
                    prompt, answer = gen_add_3digit_mixed()
                else: # full
                    prompt, answer = gen_add_2digit_mixed()
            elif op == 'sub':
                prompt, answer = gen_sub_generic(digits, allow_negative_sub)
            elif op == 'mul':
                prompt, answer = gen_mul_generic(digits)
            elif op == 'div':
                prompt, answer = gen_div_generic(digits, max_len)
            else:
                raise ValueError(f"Unknown op: {op}")
            
            # ADD EOS
            full_seq = prompt + answer + tokenizer.id_to_token[tokenizer.eos_id]
            tokens = tokenizer.encode(full_seq)
            if len(tokens) <= max_len:
                break
        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        
        # Determine split for masking
        p_ids = tokenizer.encode(prompt)
        split_idx = len(p_ids)
        
        # PADDING
        if len(tokens) < max_len:
            tokens = tokens + [tokenizer.pad_id] * (max_len - len(tokens))
            
        inp = tokens[:-1]
        lbl = tokens[1:]
        
        # Masking (Answer Only)
        masked_lbl = []
        for i, token in enumerate(lbl):
            # Allow calculating loss on EOS (which is part of lbl)
            # split_idx points to first answer token in tokens.
            # In inp/lbl shift:
            # tokens: [P0 P1 = A0 A1 EOS]
            # inp:    [P0 P1 = A0 A1]
            # lbl:    [P1 = A0 A1 EOS]
            
            # We want to predict A0 given =, A1 given A0, EOS given A1.
            # The token at inp[split_idx-1] is '='.
            # The label at lbl[split_idx-1] is A0.
            # So valid indices are >= split_idx-1.
            
            if i < (split_idx - 1) or token == tokenizer.pad_id:
                masked_lbl.append(-100)
            else:
                masked_lbl.append(token)
                
        inputs.append(inp)
        targets.append(masked_lbl)
        
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


# ============================================================
# 4. DETERMINISTIC GREEDY DECODE
# ============================================================

def greedy_generate(model, input_ids: torch.Tensor, max_new: int, eos_id: int) -> torch.Tensor:
    curr_ids = input_ids.clone()
    finished = torch.zeros(curr_ids.shape[0], dtype=torch.bool, device=curr_ids.device)
    
    for _ in range(max_new):
        with torch.no_grad():
            outputs = model(curr_ids)
            next_token_logits = outputs[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            
            # If finished, keep outputting pad (or just ignore later)
            # For simplicity, we just keep generating, but we track correctness based on EOS later.
            curr_ids = torch.cat([curr_ids, next_token], dim=1)
            
            # Check for EOS
            is_eos = (next_token.squeeze(-1) == eos_id)
            finished = finished | is_eos
            
            if finished.all():
                break
            
    return curr_ids


# ============================================================
# 5. EVALUATION
# ============================================================

def sample_eval_problem(
    stage: str,
    eval_mode: str,
    op: str,
    allow_negative_sub: bool,
    max_len: int,
) -> Tuple[str, str]:
    stage_digits = {
        '1digit': [1],
        'nocarry': [2],
        'mixed': [2],
        '3digit': [3],
    }
    if eval_mode == "stage":
        digits = stage_digits.get(stage, [2])
    elif eval_mode == "1digit":
        digits = [1]
    elif eval_mode == "nocarry":
        digits = [2]
    elif eval_mode == "3digit":
        digits = [3]
    else:
        digits = [2]
    
    if op == "add":
        if eval_mode == "stage":
            if stage == '1digit':
                return gen_add_1digit()
            if stage == 'nocarry':
                return gen_add_2digit_nocarry()
            if stage == '3digit':
                return gen_add_3digit_mixed()
            return gen_add_2digit_mixed()
        if eval_mode == "1digit":
            return gen_add_1digit()
        if eval_mode == "nocarry":
            return gen_add_2digit_nocarry()
        if eval_mode == "3digit":
            return gen_add_3digit_mixed()
        return gen_add_2digit_mixed()
    if op == "sub":
        return gen_sub_generic(digits, allow_negative_sub)
    if op == "mul":
        return gen_mul_generic(digits)
    if op == "div":
        return gen_div_generic(digits, max_len)
    raise ValueError(f"Unknown op: {op}")


def run_eval(
    model,
    tokenizer,
    stage: str,
    args,
    device,
    step: Optional[int] = None,
) -> float:
    total_acc = 0
    first_digit_acc = 0
    n_eval = args.eval_samples
    sample_str = ""
    
    eval_ops = args.eval_ops if args.eval_ops else args.train_ops
    eval_ops = [o.strip() for o in eval_ops.split(",") if o.strip()]
    
    for i in range(n_eval):
        model.reset_predictive_state()
        op = random.choice(eval_ops)
        p, a = sample_eval_problem(
            stage,
            args.eval_mode,
            op,
            args.allow_negative_sub,
            args.seq_len,
        )
        
        # Encode and move to device (Batch=1)
        p_ids = tokenizer.encode(p)
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        
        # Generate (short)
        gen_len = max(5, len(a) + 1)
        gen_out = greedy_generate(model, p_tensor, max_new=gen_len, eos_id=tokenizer.eos_id)
        
        # DEBUG: For first sample, show what model predicts at position right after '='
        if i == 0 and (step is None or step == args.eval):
            with torch.no_grad():
                # Test 1: Prompt only (eval condition)
                logits = model(p_tensor)
                probs = torch.softmax(logits[0, -1], dim=-1)
                top5 = torch.topk(probs, 5)
                print(f"\n  DEBUG [{p}] -> Answer: {a}")
                print(f"  Prompt-only (len={len(p_ids)}) - Top 5:")
                for tok_id, prob in zip(top5.indices.tolist(), top5.values.tolist()):
                    tok_str = tokenizer.id_to_token.get(tok_id, f"<{tok_id}>")
                    print(f"    {tok_str:>6} (id {tok_id:2d}): {prob*100:5.1f}%")
                
                # Test 2: Full sequence (like training) - model should predict answer at last prompt pos
                full_ids = tokenizer.encode(p + a + tokenizer.id_to_token[tokenizer.eos_id])
                full_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
                logits_full = model(full_tensor)
                # Position after '=' in training is len(prompt)-1 (since we shifted by 1)
                pos = len(p_ids) - 1  # Position of '=' in input (logits predict NEXT token)
                probs_at_eq = torch.softmax(logits_full[0, pos], dim=-1)
                top5_eq = torch.topk(probs_at_eq, 5)
                print(f"  Full-seq (len={len(full_ids)}) - Prediction at pos {pos} (after '='):")
                for tok_id, prob in zip(top5_eq.indices.tolist(), top5_eq.values.tolist()):
                    tok_str = tokenizer.id_to_token.get(tok_id, f"<{tok_id}>")
                    print(f"    {tok_str:>6} (id {tok_id:2d}): {prob*100:5.1f}%")
        
        # Decode
        # gen_out shape [1, len(p)+gen_len]
        new_toks = gen_out[0][len(p_ids):].tolist()
        
        if tokenizer.eos_id in new_toks:
            new_toks = new_toks[:new_toks.index(tokenizer.eos_id)]
        
        gen_txt = tokenizer.decode(new_toks)
        
        # Metrics
        is_correct = (gen_txt == a)
        if is_correct:
            total_acc += 1
        
        # First digit
        if len(gen_txt) > 0 and len(a) > 0 and gen_txt[0] == a[0]:
            first_digit_acc += 1
        
        if i == 0:
            sample_str = f"{p}{gen_txt} ({a})"
    
    acc = (total_acc / n_eval) * 100
    fd_acc = (first_digit_acc / n_eval) * 100
    
    step_label = f"{step:5d}" if step is not None else "FINAL"
    stage_label = "EVAL" if step is not None else "FINAL"
    print(f"{step_label:>5} |   --   | {stage_label:>8} | {acc:>4.0f} | {fd_acc:>4.0f} | {sample_str}")
    
    return acc


# ============================================================
# MAIN
# ============================================================

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2000) # Extended for 2-digit
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log", type=int, default=50)
    p.add_argument("--eval", type=int, default=250)
    p.add_argument("--eval_samples", type=int, default=25)
    p.add_argument("--seq_len", type=int, default=24)
    p.add_argument("--train_ops", default="add")
    p.add_argument("--eval_ops", default="")
    p.add_argument("--allow_negative_sub", action="store_true")
    p.add_argument("--train_3digit", action="store_true")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--max_seq_len", type=int, default=256)
    p.add_argument(
        "--eval_mode",
        choices=["stage", "1digit", "nocarry", "mixed", "3digit"],
        default="stage",
    )
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--ckpt", default="neuro_algo_v5.pt")
    args = p.parse_args()
    
    device = setup_device()
    tokenizer = ArithmeticTokenizer()
    
    print("="*70)
    print("  ALGORITHMIC REASONING v5 (REFINED)")
    print("="*70)
    ops = [o.strip() for o in args.train_ops.split(",") if o.strip()]
    print(f"Device: {device} | Steps: {args.steps} | Batch: {args.batch} | Ops: {ops}")
    if args.train_3digit:
        curriculum_label = "1-digit -> No-Carry -> Full -> 3-digit"
    else:
        curriculum_label = "1-digit -> No-Carry -> Full"
    print(f"Curriculum: {curriculum_label}")
    print("Features: EOS, Balanced Sampling, Answer-Only Loss")
    print("="*70)
    
    model_kwargs = {
        "vocab_size": tokenizer.vocab_size,
        "dim": args.dim,
        "num_layers": args.layers,
        "num_heads": args.heads,
        "max_seq_len": args.max_seq_len,
        "episodic_size": 0,  # Disable fuzzy memory
        "memory_slots": 0,   # Disable shared working memory (batch-incompatible)
        "tie_weights": False,  # Breaking Copy Bias
        "use_biological_mlp": True,   # FULL BIOLOGICAL: BiologicalMLP
        "use_standard_attention": False,  # FULL BIOLOGICAL: DendriticAttention
        "cross_branch_gating": True,  # Enable GLU-style gating in biological MLP
    }
    
    # Use manual config to Untie Weights and reduce size
    model = NeuroLLM(**model_kwargs)
    model = model.to(device)
    
    if args.eval_only:
        if not os.path.exists(args.ckpt):
            print(f"Checkpoint not found: {args.ckpt}")
            return
        checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        stage = "mixed"
        run_eval(model, tokenizer, stage, args, device, step=None)
        return
    
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    # Linear Warmup
    warmup_steps = 200
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1.0, s / warmup_steps)
    )
    
    print(f"{'STEP':>5} | {'LOSS':>6} | {'STAGE':>8} | {'ACC%':>4} | {'1ST%':>4} | {'SAMPLE':<30}")
    print("-" * 75)
    
    model.train()
    stage = '1digit'
    
    for step in range(1, args.steps + 1):
        # Curriculum Logic
        if args.train_3digit:
            if step > int(args.steps * 0.75):
                stage = '3digit'
            elif step > int(args.steps * 0.5):
                stage = 'mixed'
            elif step > int(args.steps * 0.25):
                stage = 'nocarry'
            else:
                stage = '1digit'
        else:
            if step > int(args.steps * 0.5):
                stage = 'mixed'
            elif step > int(args.steps * 0.25):
                stage = 'nocarry'
            else:
                stage = '1digit'
        
        inp, lbl = generate_batch(
            tokenizer,
            args.batch,
            stage,
            ops=ops,
            allow_negative_sub=args.allow_negative_sub,
            max_len=args.seq_len,
        )
        
        # DEBUG: Print label masking for first sample at step 1
        if step == 1:
            sample_inp = inp[0].tolist()
            sample_lbl = lbl[0].tolist()
            print("\n" + "="*60)
            print("DEBUG: Label Masking Verification (Step 1, Sample 0)")
            print("="*60)
            print(f"  Input tokens:  {[tokenizer.id_to_token.get(t, '?') for t in sample_inp]}")
            print(f"  Label tokens:  {[tokenizer.id_to_token.get(t, '?') if t != -100 else 'X' for t in sample_lbl]}")
            print(f"  Supervised positions: ", end="")
            for i, t in enumerate(sample_lbl):
                if t != -100 and t != tokenizer.pad_id:
                    print(f"[{i}]={tokenizer.id_to_token.get(t, '?')} ", end="")
            print("\n" + "="*60 + "\n")
        
        inp, lbl = inp.to(device), lbl.to(device)
        
        model.reset_predictive_state()
        optim.zero_grad()
        logits = model(inp)
        loss = F.cross_entropy(logits.view(-1, tokenizer.vocab_size), lbl.view(-1), ignore_index=-100)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        scheduler.step()
        
        if step % args.log == 0:
            print(f"{step:5d} | {loss.item():.4f} | {stage:>8} |   -  |   -  |")
            
        if step % args.eval == 0:
            model.eval()
            acc = run_eval(model, tokenizer, stage, args, device, step=step)
            
            if acc > 90 and stage == 'mixed':
                print("  [HIGH ACCURACY - SAVING]")
                model.save(args.ckpt)
                
            model.train()

    model.save(args.ckpt)

if __name__ == "__main__":
    main()
