#!/usr/bin/env python3
"""
Full Curriculum Training for Arithmetic → GSM8K.

Progressive stages (schoolbook-style):
1. 1-digit addition (no carry)
2. 1-digit addition (carry)
3. 1-digit subtraction
4. 2-digit addition (no carry)
5. 2-digit addition (ones carry, no tens carry)
6. 2-digit addition (full)
7. 2-digit subtraction (no borrow)
8. 2-digit subtraction (borrow)
9. 2-digit subtraction (full)
10. 3-digit addition (no carry)
11. 3-digit addition (carry)
12. 3-digit subtraction (no borrow)
13. 3-digit subtraction (borrow)
14. 1-digit multiplication facts
15. 2-digit × 1-digit
16. 1-digit division (exact)
17. Word problems (simple)
18. GSM8K-style problems
"""

import os
import sys
import argparse
import random
import time
import gc
import json
import re
from pathlib import Path
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM
from neurallm.brain.neuromodulation import DopamineModulatedOptimizer
from neurallm.utils.structured_sparsity import SparsityScheduler, convert_to_sparse_model

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

DATA_DIR = Path(__file__).parent / "data"


def setup_device():
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        print("Device: Apple MPS")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Device: CUDA")
        return torch.device("cuda")
    print("Device: CPU")
    return torch.device("cpu")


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
        # Split digits: "123" -> "1 2 3"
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
    "1digit_add_nocarry",  # 0+0 to 9+9, no carry
    "1digit_add_carry",    # 1-digit with carry
    "1digit_sub",        # 9-0 to 9-9
    "2digit_nocarry",    # 2-digit, ones+ones < 10, tens+tens < 10
    "2digit_smallcarry", # 2-digit, ones carry but result < 100
    "2digit_add",        # Full 2-digit addition (balanced sampling)
    "2digit_sub_noborrow",  # 2-digit subtraction without borrow
    "2digit_sub_borrow",    # 2-digit subtraction with borrow
    "2digit_sub",        # Full 2-digit subtraction
    "3digit_add_nocarry",   # 3-digit no carry
    "3digit_add_carry",     # 3-digit with carry
    "3digit_sub_noborrow",  # 3-digit no borrow
    "3digit_sub_borrow",    # 3-digit with borrow
    "mul_1digit",        # 1-digit multiplication
    "mul_2digit_1digit", # 2-digit × 1-digit
    "div_1digit",        # 1-digit division (exact)
    "word_simple",       # Simple word problems
    "gsm8k_style",       # GSM8K-style multi-step
    "algo_add_medium",   # 5-digit addition with algo scratchpad
    "algo_add_large",    # 10-digit addition with algo scratchpad
    "algebra_linear",    # Solve ax + b = c
    "novel_operators",   # In-context learning of new operators
    "number_series",     # Inductive pattern recognition
]


def extract_final_number(text: str) -> str:
    """Extract the final numeric answer from a scratchpad response."""
    if "Final:" in text:
        tail = text.split("Final:", 1)[1]
        digits = "".join(c for c in tail if c.isdigit() or c == "-")
        return digits
    digits = re.findall(r'-?\d+', text)
    return digits[-1] if digits else ""


def scratchpad_add(a: int, b: int) -> str:
    steps = []
    carry = 0
    pos = 0
    names = ["ones", "tens", "hundreds", "thousands"]
    while a > 0 or b > 0 or carry > 0:
        da = a % 10
        db = b % 10
        raw = da + db + carry
        digit = raw % 10
        new_carry = raw // 10
        label = names[pos] if pos < len(names) else f"10^{pos}"
        steps.append(f"{label}: {da}+{db}+{carry}={raw} -> {digit} carry {new_carry}")
        carry = new_carry
        a //= 10
        b //= 10
        pos += 1
    return "Steps: " + "; ".join(steps) + "."


def scratchpad_sub(a: int, b: int) -> str:
    steps = []
    borrow = 0
    pos = 0
    names = ["ones", "tens", "hundreds", "thousands"]
    while a > 0 or b > 0:
        da = a % 10
        db = b % 10
        raw = da - db - borrow
        new_borrow = 0
        if raw < 0:
            raw += 10
            new_borrow = 1
        label = names[pos] if pos < len(names) else f"10^{pos}"
        steps.append(f"{label}: {da}-{db}-{borrow}={raw} borrow {new_borrow}")
        borrow = new_borrow
        a //= 10
        b //= 10
        pos += 1
    return "Steps: " + "; ".join(steps) + "."


def scratchpad_mul(a: int, b: int, answer: int) -> str:
    return f"Steps: {a} * {b} = {answer}."



def gen_algo_addition(digits: int) -> Tuple[str, str, str]:
    """Generate step-by-step addition algorithm."""
    a = random.randint(10**(digits-1), 10**digits - 1)
    b = random.randint(10**(digits-1), 10**digits - 1)
    res = a + b
    
    # Generate Scratchpad
    s_a, s_b = str(a), str(b)
    # Pad to same length
    max_len = max(len(s_a), len(s_b))
    s_a = s_a.zfill(max_len)
    s_b = s_b.zfill(max_len)
    
    steps = []
    carry = 0
    current_digit = 0
    
    # Process from right to left
    for i in range(max_len - 1, -1, -1):
        d1 = int(s_a[i])
        d2 = int(s_b[i])
        s = d1 + d2 + carry
        new_digit = s % 10
        new_carry = s // 10
        
        steps.append(f"Pos {current_digit}: {d1} + {d2} + {carry}(carry) = {s}. Write {new_digit}, Carry {new_carry}.")
        carry = new_carry
        current_digit += 1
        
    if carry > 0:
        steps.append(f"Final carry: Write {carry}.")
        
    scratchpad = " ".join(steps)
    
    prompt = f"AlgoAdd: {a} + {b}\nSteps: {scratchpad}\nAnswer:"
    full_text = f"{prompt} {res}|"
    return prompt, str(res), full_text

def gen_algebra_linear() -> Tuple[str, str, str]:
    """Generate linear equation reasoning: ax + b = c"""
    x = random.randint(1, 20)
    a = random.randint(2, 10)
    b = random.randint(1, 50)
    op = random.choice(['+', '-'])
    
    if op == '+':
        c = a * x + b
        eq = f"{a}x + {b} = {c}"
        steps = f"Subtract {b} from both sides: {a}x = {c-b}. Divide by {a}: x = {x}."
    else:
        c = a * x - b
        eq = f"{a}x - {b} = {c}"
        steps = f"Add {b} to both sides: {a}x = {c+b}. Divide by {a}: x = {x}."
        
    prompt = f"Solve: {eq}\nReasoning: {steps}\nAnswer:"
    full_text = f"{prompt} {x}|"
    return prompt, str(x), full_text

def gen_novel_operator() -> Tuple[str, str, str]:
    """defines a new random operator and asks to solve it."""
    ops = {
        '#': lambda x, y: (x + y) * 2,
        '@': lambda x, y: x * y + x,
        '$': lambda x, y: x*x + y*y,
        '&': lambda x, y: (x + 1) * (y + 1)
    }
    
    sym = random.choice(list(ops.keys()))
    func = ops[sym]
    
    definition_text = {
        '#': "add them then double the result",
        '@': "multiply them then add the first number",
        '$': "square both and add them",
        '&': "add one to each then multiply"
    }
    
    a, b = random.randint(2, 10), random.randint(2, 10)
    res = func(a, b)
    
    prompt = f"Definition: A {sym} B means {definition_text[sym]}.\nProblem: Solve {a} {sym} {b}.\nReasoning: Following the rule, I must {definition_text[sym]}. So ({a}, {b}) becomes {res}.\nAnswer:"
    full_text = f"{prompt} {res}|"
    return prompt, str(res), full_text

def gen_number_series() -> Tuple[str, str, str]:
    """Inductive logic for number series."""
    start = random.randint(1, 10)
    types = ['arithmetic', 'geometric', 'fibonacci']
    kind = random.choice(types)
    
    if kind == 'arithmetic':
        diff = random.randint(2, 5)
        seq = [start + i*diff for i in range(5)]
        rule = f"add {diff} each time"
    elif kind == 'geometric':
        ratio = random.randint(2, 3)
        start = random.randint(1, 5) # Keep small
        seq = [start * (ratio**i) for i in range(5)]
        rule = f"multiply by {ratio} each time"
    else: # Fibonacci-like
        seq = [1, 1]
        for _ in range(3):
            seq.append(seq[-1] + seq[-2])
        rule = "add the previous two numbers"
        
    question = ", ".join(map(str, seq[:-1])) + ", ?"
    answer = str(seq[-1])
    
    prompt = f"Sequence: {question}\nReasoning: I see the pattern is to {rule}.\nAnswer:"
    full_text = f"{prompt} {answer}|"
    return prompt, str(answer), full_text



def generate_problem(
    stage: str,
    ops: List[str] = None,
    scratchpad: bool = True,
) -> Tuple[str, str, str]:
    """Generate a problem for the given stage.
    
    Returns: (prompt, answer, full_text)
    """
    ops = ops or ["+", "-"]

    if stage == "1digit_add_nocarry":
        while True:
            a = random.randint(0, 9)
            b = random.randint(0, 9)
            if a + b < 10:
                break
        answer = a + b
        question = f"{a} + {b}"

    elif stage == "1digit_add_carry":
        while True:
            a = random.randint(0, 9)
            b = random.randint(0, 9)
            if a + b >= 10:
                break
        answer = a + b
        question = f"{a} + {b}"
        
    elif stage == "1digit_sub":
        a = random.randint(0, 9)
        b = random.randint(0, a)  # Ensure non-negative result
        answer = a - b
        question = f"{a} - {b}"
        
    elif stage == "2digit_nocarry":
        # Generate 2-digit numbers where ones + ones < 10 and tens + tens < 10
        a_ones = random.randint(0, 4)
        b_ones = random.randint(0, 4)
        a_tens = random.randint(1, 4)
        b_tens = random.randint(1, 4)
        a = a_tens * 10 + a_ones
        b = b_tens * 10 + b_ones
        answer = a + b
        question = f"{a} + {b}"
        
    elif stage == "2digit_smallcarry":
        # 2-digit with ones carry but result < 100 (no tens carry)
        # ones sum >= 10 (creates carry), but tens sum + 1 < 10
        a_ones = random.randint(5, 9)
        b_ones = random.randint(10 - a_ones, 9)  # Ensure ones sum >= 10
        a_tens = random.randint(1, 4)
        b_tens = random.randint(1, 8 - a_tens)  # Ensure tens + 1 < 10
        a = a_tens * 10 + a_ones
        b = b_tens * 10 + b_ones
        answer = a + b
        question = f"{a} + {b}"
        
    elif stage == "2digit_add":
        # Balanced sampling: 50% sums < 100, 50% sums >= 100
        if random.random() < 0.5:
            target = random.randint(20, 99)
        else:
            target = random.randint(100, 198)
        
        min_a = max(10, target - 99)
        max_a = min(99, target - 10)
        
        if min_a > max_a:
            # Fallback
            a, b = random.randint(10, 99), random.randint(10, 99)
        else:
            a = random.randint(min_a, max_a)
            b = target - a
        
        answer = a + b
        question = f"{a} + {b}"
        
    elif stage == "2digit_sub_noborrow":
        a_tens = random.randint(1, 9)
        b_tens = random.randint(1, a_tens)
        a_ones = random.randint(0, 9)
        b_ones = random.randint(0, a_ones)
        a = a_tens * 10 + a_ones
        b = b_tens * 10 + b_ones
        answer = a - b
        question = f"{a} - {b}"

    elif stage == "2digit_sub_borrow":
        a_tens = random.randint(2, 9)
        b_tens = random.randint(1, a_tens - 1)
        a_ones = random.randint(0, 8)
        b_ones = random.randint(a_ones + 1, 9)
        a = a_tens * 10 + a_ones
        b = b_tens * 10 + b_ones
        answer = a - b
        question = f"{a} - {b}"
        
    elif stage == "2digit_sub":
        a = random.randint(10, 99)
        b = random.randint(10, min(99, a))
        answer = a - b
        question = f"{a} - {b}"
        
    elif stage == "3digit_add_nocarry":
        a_h = random.randint(1, 9)
        b_h = random.randint(1, 9 - a_h)
        a_t = random.randint(0, 9)
        b_t = random.randint(0, 9 - a_t)
        a_o = random.randint(0, 9)
        b_o = random.randint(0, 9 - a_o)
        a = a_h * 100 + a_t * 10 + a_o
        b = b_h * 100 + b_t * 10 + b_o
        answer = a + b
        question = f"{a} + {b}"

    elif stage == "3digit_add_carry":
        a = random.randint(100, 999)
        b = random.randint(100, 999)
        # Ensure at least one carry in ones place
        if (a % 10) + (b % 10) < 10:
            b = (b // 10) * 10 + (10 - (a % 10))
            if b > 999:
                b = 999 - (a % 10)
        answer = a + b
        question = f"{a} + {b}"

    elif stage == "3digit_sub_noborrow":
        a_h = random.randint(1, 9)
        b_h = random.randint(1, a_h)
        a_t = random.randint(0, 9)
        b_t = random.randint(0, a_t)
        a_o = random.randint(0, 9)
        b_o = random.randint(0, a_o)
        a = a_h * 100 + a_t * 10 + a_o
        b = b_h * 100 + b_t * 10 + b_o
        answer = a - b
        question = f"{a} - {b}"

    elif stage == "3digit_sub_borrow":
        a = random.randint(200, 999)
        b = random.randint(100, a - 1)
        # Force a borrow in ones place
        a_o = a % 10
        b_o = b % 10
        if a_o >= b_o:
            b = (b // 10) * 10 + min(9, a_o + 1)
        answer = a - b
        question = f"{a} - {b}"
        
    elif stage == "mul_1digit":
        a = random.randint(0, 9)
        b = random.randint(0, 9)
        answer = a * b
        question = f"{a} * {b}"

    elif stage == "mul_2digit_1digit":
        a = random.randint(10, 99)
        b = random.randint(2, 9)
        answer = a * b
        question = f"{a} * {b}"

    elif stage == "div_1digit":
        b = random.randint(2, 9)
        q = random.randint(0, 9)
        a = b * q
        answer = q
        question = f"{a} / {b}"
        
    elif stage == "word_simple":
        templates = [
            ("Alice has {a} apples. Bob gives her {b} more. How many apples does Alice have?", "+"),
            ("There are {a} birds. {b} fly away. How many birds are left?", "-"),
            ("Sam has {a} coins. He finds {b} more. How many coins does Sam have?", "+"),
            ("A store has {a} items. They sell {b}. How many items remain?", "-"),
        ]
        template, op = random.choice(templates)
        a = random.randint(10, 99)
        b = random.randint(10, min(99, a) if op == "-" else 99)
        answer = a + b if op == "+" else a - b
        question = template.format(a=a, b=b)
        
    elif stage == "gsm8k_style":
        # Multi-step problems
        templates = [
            # Two-step add
            (
                "Alice has {a} apples. She buys {b} more, then her friend gives her {c} more. How many apples does Alice have now?",
                lambda a, b, c: a + b + c
            ),
            # Add then subtract
            (
                "A store has {a} items. They receive {b} new items, then sell {c}. How many items does the store have?",
                lambda a, b, c: a + b - c
            ),
            # Multiply then add (simpler version)
            (
                "Tom has {a} boxes with {b} apples each. He gets {c} more apples. How many apples does Tom have in total?",
                lambda a, b, c: a * b + c
            ),
        ]
        template, calc = random.choice(templates)
        a = random.randint(5, 20)
        b = random.randint(5, 20)
        c = random.randint(5, min(20, a + b - 1) if "sell" in template or "subtract" in template else 20)
        answer = calc(a, b, c)
        question = template.format(a=a, b=b, c=c)
        
    elif stage == "algo_add_medium":
        return gen_algo_addition(digits=5)
    elif stage == "algo_add_large":
        return gen_algo_addition(digits=10)
    elif stage == "algebra_linear":
        return gen_algebra_linear()
    elif stage == "novel_operators":
        return gen_novel_operator()
    elif stage == "number_series":
        return gen_number_series()
    
    else:
        # Default: mixed arithmetic
        op = random.choice(ops)
        a = random.randint(1, 100)
        b = random.randint(1, 100)
        if op == "-" and a < b:
            a, b = b, a
        answer = a + b if op == "+" else a - b
        question = f"{a} {op} {b}"

    prompt = f"Question: {question}\nAnswer:\n####"
    # Add space before answer so tokens have leading spaces (matches model's bias from story pre-training)
    # Without space: "9" = token 24
    # With space: " 9" = token 860 (what model naturally outputs after story training)
    if scratchpad:
        if "+" in question:
            scratch = scratchpad_add(a, b)
        elif "-" in question:
            scratch = scratchpad_sub(a, b)
        elif "*" in question:
            scratch = scratchpad_mul(a, b, answer)
        elif "/" in question:
            scratch = scratchpad_div(a, b, answer)
        else:
            scratch = f"Steps: compute result."
        full_text = f"{prompt} {scratch} Final: {answer}|"
    else:
        full_text = f"{prompt} {answer}|"
    return prompt, str(answer), full_text


def generate_batch(
    tokenizer,
    batch_size: int,
    stage: str,
    max_len: int = 128,
    scratchpad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch for the given curriculum stage."""
    input_ids = []
    labels = []
    
    for _ in range(batch_size):
        prompt, answer, full_text = generate_problem(stage, scratchpad=scratchpad)
        tokens = tokenizer.encode(full_text, max_len)
        tokens = tokenizer.pad(tokens, max_len)
        
        inp = tokens[:-1]
        lbl = tokens[1:]
        
        # Answer-only masking
        prompt_tokens = tokenizer.encode(prompt, max_len)
        split_idx = len(prompt_tokens)
        
        masked_lbl = []
        for j, token in enumerate(lbl):
            if j < (split_idx - 1) or token == tokenizer.pad_id:
                masked_lbl.append(-100)
            else:
                masked_lbl.append(token)
        
        input_ids.append(inp)
        labels.append(masked_lbl)
    
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


# ============================================================
# EVALUATION
# ============================================================

def greedy_generate(model, input_ids: torch.Tensor, max_new: int) -> torch.Tensor:
    """Greedy decode."""
    model.eval()
    model.reset_predictive_state()  # Reset internal state before generation
    curr_ids = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(curr_ids)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            curr_ids = torch.cat([curr_ids, next_token], dim=1)
    
    model.train()
    return curr_ids


def evaluate_stage(
    model,
    tokenizer,
    stage: str,
    device,
    n_samples: int = 50,
    debug: bool = False,
    scratchpad: bool = True,
    max_new_tokens: int = 96,
) -> float:
    """Evaluate accuracy on a stage."""
    correct = 0
    samples = []
    
    model.eval()
    for i in range(n_samples):
        prompt, gold, _ = generate_problem(stage, scratchpad=scratchpad)
        
        prompt_tokens = tokenizer.encode(prompt, 64)
        input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
        
        # Debug: Check what model predicts at each position
        if debug and i == 0:
            with torch.no_grad():
                model.reset_predictive_state()
                logits = model(input_ids)
                # Look at prediction for the first answer token (position after prompt)
                probs = torch.softmax(logits[0, -1], dim=-1)
                top5 = torch.topk(probs, 5)
                print(f"    [DEBUG] Prompt: '{prompt}' -> Gold: '{gold}'")
                print(f"    [DEBUG] Prompt tokens: {prompt_tokens}")
                print(f"    [DEBUG] Top 5 predictions for first answer token:")
                for tok_id, prob in zip(top5.indices.tolist(), top5.values.tolist()):
                    tok_str = tokenizer.decode([tok_id])
                    print(f"      '{tok_str}' (id={tok_id}): {prob*100:.1f}%")
        
        model.reset_predictive_state()
        output = greedy_generate(model, input_ids, max_new=max_new_tokens)
        new_tokens = output[0, len(prompt_tokens):].tolist()
        
        # Debug: show raw tokens
        if debug and i < 3:
            print(f"    [DEBUG] prompt_tokens: {prompt_tokens}")
            print(f"    [DEBUG] new_tokens: {new_tokens}")
        
        # Stop at pad
        if tokenizer.pad_id in new_tokens:
            new_tokens = new_tokens[:new_tokens.index(tokenizer.pad_id)]
        
        pred_raw = tokenizer.decode(new_tokens)
        
        # Stop at EOS marker '|' if present
        if '|' in pred_raw:
            pred_raw = pred_raw[:pred_raw.index('|')]
        
        pred = pred_raw.strip()
        pred_digits = extract_final_number(pred_raw)
        
        is_correct = (pred_digits == gold)
        if is_correct:
            correct += 1
        
        # Store samples for debug
        if i < 5:
            samples.append({
                "prompt": prompt.split("Question: ")[1].split("\n")[0] if "Question:" in prompt else prompt[:30],
                "gold": gold,
                "pred_raw": pred_raw,
                "pred": pred_digits,
                "correct": is_correct,
            })
    
    model.train()
    
    # Print sample predictions
    if debug or correct == 0:
        print("    [DEBUG] Sample predictions:")
        for s in samples[:3]:
            status = "✓" if s["correct"] else "✗"
            print(f"      {status} '{s['prompt']}' -> raw='{s['pred_raw']}' digits='{s['pred']}' (gold: {s['gold']})")
    
    return correct / n_samples * 100


# ============================================================
# TRAINING
# ============================================================

def train_stage(
    model,
    tokenizer,
    device,
    stage: str,
    steps: int = 1000,
    batch_size: int = 32,
    lr: float = 3e-4,
    eval_every: int = 200,
    target_acc: float = 80.0,
    max_len: int = 128,
    debug_eval: bool = True,
    scratchpad: bool = True,
    pred_loss_weight: float = 0.0,
    use_hebbian: bool = False,
    neuromod_reward: bool = False,
    reward_scale: float = 1.0,
    eval_max_new: int = 96,
) -> float:
    """Train on a single curriculum stage until target accuracy or max steps."""
    base_optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    optimizer = base_optimizer
    if neuromod_reward:
        optimizer = DopamineModulatedOptimizer(base_optimizer, model.neuromod)
    
    # Warmup
    warmup_steps = min(100, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        base_optimizer, lambda s: min(1.0, s / warmup_steps) if warmup_steps > 0 else 1.0
    )
    
    print(f"\n  Training stage: {stage} | Steps: {steps} | Target: {target_acc:.0f}%")
    
    best_acc = 0.0
    model.train()
    
    reward_signal = 0.0
    for step in range(1, steps + 1):
        input_ids, labels = generate_batch(tokenizer, batch_size, stage, max_len, scratchpad=scratchpad)
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        
        model.reset_predictive_state()  # Reset internal state before each batch
        optimizer.zero_grad()
        if pred_loss_weight > 0.0:
            logits, pred_loss = model(input_ids, return_pred_loss=True)
        else:
            logits = model(input_ids)
        loss = F.cross_entropy(
            logits.reshape(-1, model.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
        )
        if pred_loss_weight > 0.0:
            loss = loss + (pred_loss_weight * pred_loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if isinstance(optimizer, DopamineModulatedOptimizer):
            optimizer.step(loss=loss.item(), reward=reward_signal)
        else:
            optimizer.step()
        scheduler.step()
        if isinstance(optimizer, DopamineModulatedOptimizer):
            optimizer._base_lrs = [pg["lr"] for pg in optimizer.optimizer.param_groups]
        if use_hebbian:
            model.hebbian_update()
        
        if step % 50 == 0:
            if pred_loss_weight > 0.0:
                print(f"    Step {step}/{steps} | Loss: {loss.item():.4f} | PredLoss: {pred_loss.item():.4f}")
            else:
                print(f"    Step {step}/{steps} | Loss: {loss.item():.4f}")
        
        # Debug: show what we're training on at step 1
        if step == 1:
            sample_inp = input_ids[0].tolist()
            sample_lbl = labels[0].tolist()
            # Find supervised positions
            supervised = [(i, t) for i, t in enumerate(sample_lbl) if t != -100]
            print(f"    [DEBUG] Training data sample:")
            print(f"      Full input: {tokenizer.decode(sample_inp)[:50]}...")
            print(f"      Supervised tokens: {[(i, tokenizer.decode([t])) for i, t in supervised[:5]]}")
        
        if step % eval_every == 0:
            acc = evaluate_stage(
                model,
                tokenizer,
                stage,
                device,
                n_samples=30,
                debug=debug_eval,
                scratchpad=scratchpad,
                max_new_tokens=eval_max_new,
            )
            print(f"    Step {step}/{steps} | Eval Acc: {acc:.1f}%")
            reward_signal = (acc / 100.0) * reward_scale
            
            best_acc = max(best_acc, acc)
            
            if acc >= target_acc:
                print(f"    ✓ Target accuracy reached! ({acc:.1f}% >= {target_acc:.0f}%)")
                return acc
        
        # Memory cleanup
        if step % 100 == 0:
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    
    # Final eval
    final_acc = evaluate_stage(
        model,
        tokenizer,
        stage,
        device,
        n_samples=50,
        scratchpad=scratchpad,
        max_new_tokens=eval_max_new,
    )
    print(f"    Final Acc: {final_acc:.1f}%")
    return max(best_acc, final_acc)


def main():
    parser = argparse.ArgumentParser(description="Full curriculum training for arithmetic → GSM8K")
    parser.add_argument("--checkpoint", type=str, default=None, help="Load from checkpoint")
    parser.add_argument("--output", type=str, default="neuro_curriculum.pt", help="Output checkpoint")
    parser.add_argument("--steps_per_stage", type=int, default=2000, help="Max steps per stage")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--target_acc", type=float, default=70.0, help="Target accuracy to advance stage")
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--start_stage", type=int, default=0, help="Start from this stage index")
    parser.add_argument("--size", choices=["tiny", "small"], default="small")
    parser.add_argument("--from_scratch", action="store_true", help="Train from scratch (ignore checkpoint)")
    parser.add_argument(
        "--debug_eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print debug details on every eval",
    )
    parser.add_argument(
        "--scratchpad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include scratchpad steps before final answer",
    )
    parser.add_argument("--pred_loss_weight", type=float, default=0.0, help="Weight for predictive coding loss")
    parser.add_argument(
        "--hebbian",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply Hebbian updates each step",
    )
    parser.add_argument(
        "--neuromod_reward",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Modulate learning rate using reward signal",
    )
    parser.add_argument("--reward_scale", type=float, default=1.0, help="Scale factor for reward signal")
    parser.add_argument("--eval_max_new", type=int, default=96, help="Max new tokens during eval")
    # Biological Args
    parser.add_argument("--max_pondering", type=int, default=2)
    parser.add_argument("--use_symbolic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_causal", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cross_branch_gating", action=argparse.BooleanOptionalAction, default=True, help="Enable GLU-style gating in biological MLP")
    # Advanced Techniques
    parser.add_argument("--use_delta_residual", action=argparse.BooleanOptionalAction, default=False, help="Use Deep Delta Learning residual connections")
    parser.add_argument("--use_parallel_verifier", action=argparse.BooleanOptionalAction, default=False, help="Use parallel verification loops for reasoning")
    parser.add_argument("--sparsity_target", type=float, default=0.0, help="Target sparsity (0.0 = no pruning, 0.5 = 50%% sparse)")
    parser.add_argument("--sparsity_pattern", choices=["unstructured", "2:4"], default="2:4", help="Sparsity pattern for pruning")
    args = parser.parse_args()
    
    device = setup_device()
    tokenizer = BPETokenizer(digit_split=True)
    print(f"Tokenizer: BPE (vocab={tokenizer.vocab_size:,})")
    
    # Load or create model
    if args.checkpoint and Path(args.checkpoint).exists() and not args.from_scratch:
        print(f"Loading from {args.checkpoint}")
        model = NeuroLLM.load(args.checkpoint, device)
    else:
        if args.from_scratch:
            print(f"Creating fresh NeuroLLM ({args.size}) from scratch")
        else:
            print(f"Creating NeuroLLM ({args.size})")
        
        # Create with biological features
        model = NeuroLLM.create(
            vocab_size=tokenizer.vocab_size,
            size=args.size,
            max_pondering=args.max_pondering,
            use_symbolic=args.use_symbolic,
            use_causal=args.use_causal,
            cross_branch_gating=args.cross_branch_gating,
            use_delta_residual=args.use_delta_residual,
        )
    
    # Log advanced technique settings
    if args.use_delta_residual:
        print("  [DDL] Deep Delta Learning residuals: ENABLED")
    if args.use_parallel_verifier:
        print("  [PV] Parallel Verification Loops: ENABLED (via training callback)")
    if args.sparsity_target > 0:
        print(f"  [SPARSITY] Target: {args.sparsity_target*100:.0f}% ({args.sparsity_pattern} pattern)")
    
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    
    print("\n" + "=" * 60)
    print("  CURRICULUM TRAINING")
    print("=" * 60)
    print(f"Stages: {' → '.join(STAGES)}")
    print("=" * 60)
    
    # Setup sparsity scheduler if enabled
    sparsity_scheduler = None
    if args.sparsity_target > 0:
        total_steps = len(STAGES) * args.steps_per_stage
        sparsity_scheduler = SparsityScheduler(
            model,
            target_sparsity=args.sparsity_target,
            start_step=total_steps // 4,  # Start pruning after 25% of training
            end_step=total_steps * 3 // 4,  # Reach target at 75% of training
            pruning_frequency=args.steps_per_stage // 10,
            pattern=args.sparsity_pattern,
            exclude_layers=["token_embedding", "output"],  # Don't prune embeddings
        )
        print(f"  [SPARSITY] Scheduler initialized: prune steps {sparsity_scheduler.start_step}-{sparsity_scheduler.end_step}")
    
    results = {}
    
    for i, stage in enumerate(STAGES):
        if i < args.start_stage:
            print(f"\nSkipping stage {i}: {stage}")
            continue
        
        print(f"\n{'=' * 50}")
        print(f"  STAGE {i+1}/{len(STAGES)}: {stage.upper()}")
        print(f"{'=' * 50}")
        
        acc = train_stage(
            model=model,
            tokenizer=tokenizer,
            device=device,
            stage=stage,
            steps=args.steps_per_stage,
            batch_size=args.batch_size,
            lr=args.lr,
            eval_every=args.eval_every,
            target_acc=args.target_acc,
            debug_eval=args.debug_eval,
            scratchpad=args.scratchpad,
            pred_loss_weight=args.pred_loss_weight,
            use_hebbian=args.hebbian,
            neuromod_reward=args.neuromod_reward,
            reward_scale=args.reward_scale,
            eval_max_new=args.eval_max_new,
        )
        
        results[stage] = acc
        
        # Save checkpoint after each stage
        model.save(args.output)
        print(f"  Saved to {args.output}")
    
    # Apply final sparsity conversion if enabled
    if args.sparsity_target > 0:
        print(f"\n  [SPARSITY] Applying final {args.sparsity_target*100:.0f}% sparsity ({args.sparsity_pattern} pattern)...")
        _, stats = convert_to_sparse_model(model, args.sparsity_target, args.sparsity_pattern)
        print(f"  [SPARSITY] Final sparsity: {stats['overall_sparsity']*100:.1f}%")
        model.save(args.output.replace('.pt', '_sparse.pt'))
        print(f"  Saved sparse model to {args.output.replace('.pt', '_sparse.pt')}")
    
    # Final summary
    print("\n" + "=" * 60)
    print("  CURRICULUM COMPLETE")
    print("=" * 60)
    for stage, acc in results.items():
        status = "✓" if acc >= args.target_acc else "✗"
        print(f"  {status} {stage}: {acc:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
