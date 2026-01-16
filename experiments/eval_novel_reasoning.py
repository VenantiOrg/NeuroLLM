#!/usr/bin/env python3
"""
Novel Reasoning Benchmark Suite.

Focus:
1) Compositional logic (multi-hop inference)
2) Length extrapolation (OOD length generalization)
3) Counterfactual reasoning (intervention)
4) Memory-based novelty (episodic recall quality)

Usage:
  python3.11 eval_novel_reasoning.py --suite length --model-type dendritic --ckpt path.pt
  python3.11 eval_novel_reasoning.py --suite all
"""

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import ArithmeticTokenizer, greedy_generate, setup_device
from neurallm.models import NeuroLLM, BrainLLM, ReasoningLLM
from neurallm.models.dendritic_llm import DendriticLLM


# ===============================
# Helpers
# ===============================

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)


def decode_answer(tokenizer: ArithmeticTokenizer, tokens: torch.Tensor, prompt_len: int, eos_id: int) -> str:
    out = tokens[0, prompt_len:].tolist()
    if eos_id in out:
        out = out[:out.index(eos_id)]
    return tokenizer.decode(out)


def generate_answer(model, tokenizer: ArithmeticTokenizer, prompt: str, max_new: int, device: torch.device) -> str:
    p_ids = tokenizer.encode(prompt)
    p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
    if hasattr(model, "reset_state"):
        model.reset_state()
    out = greedy_generate(model, p_tensor, max_new=max_new, eos_id=tokenizer.eos_id)
    return decode_answer(tokenizer, out, len(p_ids), tokenizer.eos_id)


def sample_number(num_digits: int) -> int:
    if num_digits <= 1:
        return random.randint(0, 9)
    low = 10 ** (num_digits - 1)
    high = (10 ** num_digits) - 1
    return random.randint(low, high)


# ===============================
# 2) Length Extrapolation
# ===============================

def _reverse_digits(n: int) -> str:
    return str(n)[::-1]


def _add_with_carry(a: int, b: int) -> Tuple[str, str]:
    a_digits = [int(x) for x in _reverse_digits(a)]
    b_digits = [int(x) for x in _reverse_digits(b)]
    max_len = max(len(a_digits), len(b_digits))
    carry = 0
    sum_digits = []
    carries = []
    for i in range(max_len):
        da = a_digits[i] if i < len(a_digits) else 0
        db = b_digits[i] if i < len(b_digits) else 0
        total = da + db + carry
        sum_digits.append(total % 10)
        carry = 1 if total >= 10 else 0
        carries.append(carry)
    if carry:
        sum_digits.append(carry)
        carries.append(0)
    return "".join(str(d) for d in sum_digits), "".join(str(c) for c in carries)

def _sub_with_borrow(a: int, b: int) -> Tuple[str, str]:
    a_digits = [int(x) for x in _reverse_digits(a)]
    b_digits = [int(x) for x in _reverse_digits(b)]
    max_len = max(len(a_digits), len(b_digits))
    borrow = 0
    result_digits = []
    borrows = []
    for i in range(max_len):
        da = a_digits[i] if i < len(a_digits) else 0
        db = b_digits[i] if i < len(b_digits) else 0
        diff = da - db - borrow
        if diff < 0:
            diff += 10
            borrow = 1
        else:
            borrow = 0
        result_digits.append(diff)
        borrows.append(borrow)
    return "".join(str(d) for d in result_digits), "".join(str(b) for b in borrows)


def gen_add(digits: int, reverse_add: bool = False, include_carry: bool = False) -> Tuple[str, str]:
    a = sample_number(digits)
    b = sample_number(digits)
    if reverse_add:
        prompt = f"{_reverse_digits(a)}+{_reverse_digits(b)}="
        sum_rev, carry_rev = _add_with_carry(a, b)
        expected = f"{sum_rev},{carry_rev}" if include_carry else sum_rev
        return prompt, expected
    return f"{a}+{b}=", str(a + b)


def gen_sub(
    digits: int,
    reverse_sub: bool = False,
    include_borrow: bool = False,
) -> Tuple[str, str]:
    a = sample_number(digits)
    b = sample_number(digits)
    if a < b:
        a, b = b, a
    if reverse_sub:
        prompt = f"{_reverse_digits(a)}-{_reverse_digits(b)}="
        if include_borrow:
            result_rev, borrow_rev = _sub_with_borrow(a, b)
            expected = f"{result_rev},{borrow_rev}"
        else:
            expected = _reverse_digits(a - b)
        return prompt, expected
    if include_borrow:
        result_rev, borrow_rev = _sub_with_borrow(a, b)
        result_raw = result_rev[::-1]
        borrow_raw = borrow_rev[::-1]
        trim = 0
        while trim < len(result_raw) - 1 and result_raw[trim] == "0":
            trim += 1
        result = result_raw[trim:]
        borrow = borrow_raw[trim:]
        return f"{a}-{b}=", f"{result},{borrow}"
    return f"{a}-{b}=", str(a - b)


def gen_mul(digits: int, reverse_mul: bool = False, mul_b_digits: int = 2) -> Tuple[str, str]:
    a = sample_number(digits)
    b_digits = min(digits, mul_b_digits) if mul_b_digits > 0 else digits
    b = sample_number(b_digits)
    if reverse_mul:
        prompt = f"{_reverse_digits(a)}*{_reverse_digits(b)}="
        expected = _reverse_digits(a * b)
        return prompt, expected
    return f"{a}*{b}=", str(a * b)


def gen_reverse(length: int) -> Tuple[str, str]:
    seq = ''.join(str(random.randint(0, 9)) for _ in range(length))
    return f"{seq}<", seq[::-1]


def gen_sort(length: int) -> Tuple[str, str]:
    items = [random.randint(0, 9) for _ in range(length)]
    prompt = "[" + ",".join(str(x) for x in items) + "]="
    expected = "[" + ",".join(str(x) for x in sorted(items)) + "]"
    return prompt, expected


def gen_logic(chain_len: int) -> Tuple[str, str]:
    symbols = list(range(10))
    chain = random.sample(symbols, chain_len + 1)
    rules = [f"{chain[i]}>{chain[i+1]}" for i in range(chain_len)]
    prompt = ",".join(rules) + f",{chain[0]}>?="
    expected = str(chain[-1])
    return prompt, expected


def gen_analogy(_: int) -> Tuple[str, str]:
    a = random.randint(0, 9)
    b = random.randint(0, 9)
    c = random.randint(0, 9)
    delta = (b - a) % 10
    ans = (c + delta) % 10
    prompt = f"[{a}>{b}],[{c}>?]="
    expected = str(ans)
    return prompt, expected


def gen_grammar(_: int) -> Tuple[str, str]:
    subj = random.randint(0, 9)
    verb = "is" if subj % 2 == 1 else "are"
    prompt = f"{subj}v="
    return prompt, verb


def eval_length_extrapolation(
    model,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
    samples: int,
    train_digits: Tuple[int, int],
    test_digits: Tuple[int, int],
    train_len: Tuple[int, int],
    test_len: Tuple[int, int],
    task_names: Optional[List[str]] = None,
    reverse_add: bool = False,
    include_carry: bool = False,
    reverse_sub: bool = False,
    include_borrow: bool = False,
    reverse_mul: bool = False,
    mul_b_digits: int = 2,
) -> Dict:
    tasks = {
        "add": gen_add,
        "sub": gen_sub,
        "mul": gen_mul,
        "reverse": gen_reverse,
        "sort": gen_sort,
        "logic": gen_logic,
        "analogy": gen_analogy,
        "grammar": gen_grammar,
    }
    if task_names:
        tasks = {name: fn for name, fn in tasks.items() if name in task_names}

    def run_range(label: str, digit_range: Tuple[int, int], len_range: Tuple[int, int]) -> Dict:
        results = {}
        for name, fn in tasks.items():
            correct = 0
            total = 0
            for _ in range(samples):
                if name in {"add", "sub", "mul", "logic", "analogy", "grammar"}:
                    digits = random.randint(digit_range[0], digit_range[1])
                    if name == "add":
                        prompt, expected = fn(digits, reverse_add=reverse_add, include_carry=include_carry)
                    elif name == "sub":
                        prompt, expected = fn(digits, reverse_sub=reverse_sub, include_borrow=include_borrow)
                    elif name == "mul":
                        prompt, expected = fn(digits, reverse_mul=reverse_mul, mul_b_digits=mul_b_digits)
                    else:
                        prompt, expected = fn(digits)
                else:
                    length = random.randint(len_range[0], len_range[1])
                    prompt, expected = fn(length)
                max_new = max(len(expected) + 2, 4)
                pred = generate_answer(model, tokenizer, prompt, max_new=max_new, device=device)
                if pred == expected:
                    correct += 1
                total += 1
            results[name] = {
                "accuracy": (correct / total) if total else 0.0,
                "correct": correct,
                "total": total,
            }
        return {label: results}

    out = {}
    out.update(run_range("train_range", train_digits, train_len))
    out.update(run_range("test_range", test_digits, test_len))
    return out


# ===============================
# 1) Compositional Logic
# ===============================

def gen_chain_query(chain_len: int, symbol_pool: List[int]) -> Tuple[str, str]:
    chain = random.sample(symbol_pool, chain_len + 1)
    rules = [f"{chain[i]}>{chain[i+1]}" for i in range(chain_len)]
    prompt = ",".join(rules) + f",{chain[0]}>?"
    expected = str(chain[-1])
    return prompt, expected


def eval_compositional_logic(
    model,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
    samples: int,
    train_chain: Tuple[int, int],
    test_chain: Tuple[int, int],
    train_symbols: List[int],
    test_symbols: List[int],
) -> Dict:
    def run_range(label: str, chain_range: Tuple[int, int], symbols: List[int]) -> Dict:
        correct = 0
        total = 0
        for _ in range(samples):
            chain_len = random.randint(chain_range[0], chain_range[1])
            prompt, expected = gen_chain_query(chain_len, symbols)
            pred = generate_answer(model, tokenizer, prompt, max_new=4, device=device)
            if pred == expected:
                correct += 1
            total += 1
        return {label: {"accuracy": (correct / total) if total else 0.0, "correct": correct, "total": total}}

    out = {}
    out.update(run_range("train_chain", train_chain, train_symbols))
    out.update(run_range("test_chain", test_chain, test_symbols))
    return out


# ===============================
# 3) Counterfactual Reasoning (Synthetic)
# ===============================

def gen_counterfactual(chain_len: int) -> Tuple[str, str]:
    # Chain: 2=1,3=2,...,(n)=n-1 ; intervention: set1=value ; query: n=?
    value = random.randint(0, 1)
    rules = [f"{i+2}={i+1}" for i in range(chain_len - 1)]
    prompt = ",".join(rules) + f",set1={value},{chain_len+1}=?"
    expected = str(value)
    return prompt, expected


def eval_counterfactual(
    model,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
    samples: int,
    train_chain: Tuple[int, int],
    test_chain: Tuple[int, int],
) -> Dict:
    def run_range(label: str, chain_range: Tuple[int, int]) -> Dict:
        correct = 0
        total = 0
        for _ in range(samples):
            chain_len = random.randint(chain_range[0], chain_range[1])
            prompt, expected = gen_counterfactual(chain_len)
            pred = generate_answer(model, tokenizer, prompt, max_new=3, device=device)
            if pred == expected:
                correct += 1
            total += 1
        return {label: {"accuracy": (correct / total) if total else 0.0, "correct": correct, "total": total}}

    out = {}
    out.update(run_range("train_chain", train_chain))
    out.update(run_range("test_chain", test_chain))
    return out


# ===============================
# 4) Memory-based Novelty
# ===============================

def eval_memory_recall(
    model: DendriticLLM,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
    samples: int,
) -> Dict:
    if model.episodic_memory is None:
        return {"enabled": False, "reason": "episodic_memory disabled"}

    # Store random prompt/answer pairs in episodic memory.
    for _ in range(samples):
        prompt, expected = gen_add(1)
        p_ids = tokenizer.encode(prompt)
        e_ids = tokenizer.encode(expected)
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        e_tensor = torch.tensor([e_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            context = model.tok_embedding(p_tensor).mean(dim=(0, 1))
            response = model.tok_embedding(e_tensor).mean(dim=(0, 1))
        model.store_episode(context, response, reward=1.0)

    # Query and measure cosine similarity to stored response embedding.
    sims = []
    for _ in range(samples):
        prompt, expected = gen_add(1)
        p_ids = tokenizer.encode(prompt)
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            query = model.tok_embedding(p_tensor).mean(dim=(0, 1))
            recalled = model.episodic_memory.recall(query)
            expected_ids = tokenizer.encode(expected)
            expected_tensor = torch.tensor([expected_ids], dtype=torch.long, device=device)
            expected_embed = model.tok_embedding(expected_tensor).mean(dim=(0, 1))
            if recalled.dim() == 1:
                recalled = recalled.unsqueeze(0)
            expected_embed = expected_embed.unsqueeze(0)
            sim = torch.nn.functional.cosine_similarity(recalled, expected_embed, dim=-1).mean().item()
            sims.append(sim)

    return {
        "enabled": True,
        "avg_cosine_similarity": sum(sims) / len(sims) if sims else 0.0,
        "samples": samples,
    }


# ===============================
# Model Loading
# ===============================

def load_dendritic_model(
    ckpt: Optional[str],
    device: torch.device,
    vocab_size: int,
    overrides: Dict[str, Optional[int]],
) -> DendriticLLM:
    config = {"vocab_size": vocab_size}
    if ckpt and Path(ckpt).exists():
        checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict):
            config.update(checkpoint.get("config", {}))
            state_dict = checkpoint.get("model_state") or checkpoint.get("model_state_dict")
        else:
            state_dict = checkpoint
        for key, value in overrides.items():
            if value is not None:
                config[key] = value
        model = DendriticLLM(**config)
        if state_dict is not None:
            model.load_state_dict(state_dict, strict=False)
    else:
        for key, value in overrides.items():
            if value is not None:
                config[key] = value
        model = DendriticLLM(**config)
    return model.to(device)


def load_model(
    model_type: str,
    ckpt: Optional[str],
    device: torch.device,
    vocab_size: int,
    overrides: Dict[str, Optional[int]],
):
    if model_type == "neuro":
        if ckpt and Path(ckpt).exists():
            return NeuroLLM.load(ckpt, device)
        return NeuroLLM.create(vocab_size=vocab_size).to(device)
    if model_type == "brain":
        return BrainLLM(vocab_size=vocab_size).to(device)
    if model_type == "reasoning":
        return ReasoningLLM(vocab_size=vocab_size).to(device)
    return load_dendritic_model(ckpt, device, vocab_size, overrides)


# ===============================
# Main
# ===============================

def parse_range(value: str) -> Tuple[int, int]:
    if "-" in value:
        a, b = value.split("-")
        return int(a), int(b)
    v = int(value)
    return v, v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="length", choices=["length", "composition", "counterfactual", "memory", "all"])
    parser.add_argument("--model-type", default="dendritic", choices=["dendritic", "neuro", "brain", "reasoning"])
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--memory-slots", type=int, default=None)
    parser.add_argument("--episodic-size", type=int, default=None)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-digits", default="1-3")
    parser.add_argument("--test-digits", default="4-6")
    parser.add_argument("--train-len", default="3-5")
    parser.add_argument("--test-len", default="6-8")
    parser.add_argument("--train-chain", default="2-2")
    parser.add_argument("--test-chain", default="3-4")
    parser.add_argument("--output", default="novel_reasoning_results.json")
    args = parser.parse_args()

    set_seed(args.seed)
    device = setup_device()
    tokenizer = ArithmeticTokenizer()

    overrides = {
        "dim": args.dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "max_seq_len": args.max_seq_len,
        "memory_slots": args.memory_slots,
        "episodic_size": args.episodic_size,
    }
    model = load_model(args.model_type, args.ckpt, device, tokenizer.vocab_size, overrides)
    model.eval()

    results = {
        "suite": args.suite,
        "model_type": args.model_type,
        "checkpoint": args.ckpt or "",
        "device": str(device),
        "samples": args.samples,
    }

    start = time.time()

    if args.suite in {"length", "all"}:
        results["length_extrapolation"] = eval_length_extrapolation(
            model,
            tokenizer,
            device,
            args.samples,
            parse_range(args.train_digits),
            parse_range(args.test_digits),
            parse_range(args.train_len),
            parse_range(args.test_len),
        )

    if args.suite in {"composition", "all"}:
        train_symbols = [0, 1, 2, 3, 4]
        test_symbols = [5, 6, 7, 8, 9]
        results["compositional_logic"] = eval_compositional_logic(
            model,
            tokenizer,
            device,
            args.samples,
            parse_range(args.train_chain),
            parse_range(args.test_chain),
            train_symbols,
            test_symbols,
        )

    if args.suite in {"counterfactual", "all"}:
        results["counterfactual"] = eval_counterfactual(
            model,
            tokenizer,
            device,
            args.samples,
            parse_range(args.train_chain),
            parse_range(args.test_chain),
        )

    if args.suite in {"memory", "all"}:
        if not isinstance(model, DendriticLLM):
            results["memory"] = {"enabled": False, "reason": "requires DendriticLLM"}
        else:
            results["memory"] = eval_memory_recall(model, tokenizer, device, args.samples)

    results["elapsed_sec"] = time.time() - start

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
