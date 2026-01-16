#!/usr/bin/env python3
"""
NeuroLLM Reasoning Benchmark Suite.

Comprehensive evaluation of reasoning capabilities:
1. Arithmetic accuracy by digit count
2. Per-position error analysis (carry propagation)
3. Operation comparison (add/sub/mul)
4. Generalization tests (train→test distribution shift)
5. Model comparison (NeuroLLM vs baseline)

Usage:
    python3.11 eval_reasoning_suite.py --ckpt neuro_algo_v5.pt --samples 200
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import ArithmeticTokenizer, greedy_generate, setup_device
from neurallm.models import NeuroLLM


# ============================================================
# DATA CLASSES FOR RESULTS
# ============================================================

@dataclass
class DigitAccuracy:
    """Per-position accuracy (right-aligned)."""
    position: int  # 0=ones, 1=tens, 2=hundreds
    correct: int = 0
    total: int = 0
    
    @property
    def accuracy(self) -> float:
        return (self.correct / self.total * 100) if self.total > 0 else 0.0


@dataclass
class OperationResult:
    """Results for a single operation type."""
    operation: str
    digit_count: int
    exact_correct: int = 0
    first_digit_correct: int = 0
    total: int = 0
    position_stats: Dict[int, DigitAccuracy] = field(default_factory=dict)
    carry_correct: int = 0
    carry_total: int = 0
    examples: List[Dict] = field(default_factory=list)
    
    @property
    def exact_accuracy(self) -> float:
        return (self.exact_correct / self.total * 100) if self.total > 0 else 0.0
    
    @property
    def first_digit_accuracy(self) -> float:
        return (self.first_digit_correct / self.total * 100) if self.total > 0 else 0.0
    
    @property
    def carry_accuracy(self) -> float:
        return (self.carry_correct / self.carry_total * 100) if self.carry_total > 0 else 0.0


@dataclass
class BenchmarkResults:
    """Complete benchmark results."""
    model_name: str
    checkpoint: str
    timestamp: str
    device: str
    results: Dict[str, OperationResult] = field(default_factory=dict)
    inference_time_ms: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "checkpoint": self.checkpoint,
            "timestamp": self.timestamp,
            "device": self.device,
            "inference_time_ms": self.inference_time_ms,
            "results": {
                key: {
                    "operation": r.operation,
                    "digit_count": r.digit_count,
                    "exact_accuracy": r.exact_accuracy,
                    "first_digit_accuracy": r.first_digit_accuracy,
                    "carry_accuracy": r.carry_accuracy,
                    "total_samples": r.total,
                    "position_accuracies": {
                        str(pos): acc.accuracy 
                        for pos, acc in r.position_stats.items()
                    },
                    "examples": r.examples[:5],
                }
                for key, r in self.results.items()
            }
        }


# ============================================================
# PROBLEM GENERATORS
# ============================================================

def sample_number(num_digits: int, allow_zero: bool = True) -> int:
    if num_digits <= 1:
        return random.randint(0 if allow_zero else 1, 9)
    low = 10 ** (num_digits - 1)
    high = (10 ** num_digits) - 1
    return random.randint(low, high)


def has_carry(a: int, b: int) -> bool:
    """Check if addition a + b involves carry."""
    while a > 0 or b > 0:
        if (a % 10) + (b % 10) >= 10:
            return True
        a //= 10
        b //= 10
    return False


def gen_add(digits: int, force_carry: Optional[bool] = None) -> Tuple[str, str, bool]:
    """Generate addition problem. Returns (prompt, answer, has_carry)."""
    for _ in range(100):
        a = sample_number(digits)
        b = sample_number(digits)
        carry = has_carry(a, b)
        if force_carry is None or force_carry == carry:
            return f"{a}+{b}=", str(a + b), carry
    # Fallback
    a = sample_number(digits)
    b = sample_number(digits)
    return f"{a}+{b}=", str(a + b), has_carry(a, b)


def gen_sub(digits: int, allow_negative: bool = False) -> Tuple[str, str, bool]:
    """Generate subtraction problem."""
    a = sample_number(digits)
    b = sample_number(digits)
    if not allow_negative and a < b:
        a, b = b, a
    # "borrow" is similar to carry for subtraction
    has_borrow = any((int(d1) - int(d2)) < 0 for d1, d2 in zip(str(a).zfill(digits), str(b).zfill(digits)))
    return f"{a}-{b}=", str(a - b), has_borrow


def gen_mul(digits: int) -> Tuple[str, str, bool]:
    """Generate multiplication problem."""
    a = sample_number(digits)
    b = sample_number(min(digits, 2))  # Keep multiplier smaller
    return f"{a}*{b}=", str(a * b), False


# ============================================================
# EVALUATION LOGIC
# ============================================================

def right_align_positions(expected: str, predicted: str) -> List[Tuple[str, str, int]]:
    """Right-align digits and return (expected, predicted, position) tuples."""
    result = []
    max_len = max(len(expected), len(predicted))
    exp_padded = expected.zfill(max_len)
    pred_padded = predicted.zfill(max_len) if len(predicted) <= max_len else predicted[-max_len:]
    
    for i in range(max_len):
        pos = max_len - 1 - i  # Right-to-left position (0=ones)
        e_char = exp_padded[i] if i < len(exp_padded) else ""
        p_char = pred_padded[i] if i < len(pred_padded) else ""
        result.append((e_char, p_char, pos))
    
    return result


def evaluate_single(
    model: NeuroLLM,
    tokenizer: ArithmeticTokenizer,
    prompt: str,
    expected: str,
    has_carry: bool,
    result: OperationResult,
    device: torch.device,
) -> bool:
    """Evaluate a single problem. Returns True if exactly correct."""
    # Encode prompt
    p_ids = tokenizer.encode(prompt)
    p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
    
    # Generate
    gen_len = max(6, len(expected) + 2)
    model.reset_predictive_state()
    gen_out = greedy_generate(model, p_tensor, max_new=gen_len, eos_id=tokenizer.eos_id)
    
    # Decode
    new_toks = gen_out[0][len(p_ids):].tolist()
    if tokenizer.eos_id in new_toks:
        new_toks = new_toks[:new_toks.index(tokenizer.eos_id)]
    predicted = tokenizer.decode(new_toks)
    
    # Update stats
    result.total += 1
    exact = predicted == expected
    if exact:
        result.exact_correct += 1
    
    # First digit
    if len(predicted) > 0 and len(expected) > 0 and predicted[0] == expected[0]:
        result.first_digit_correct += 1
    
    # Per-position accuracy
    for exp_c, pred_c, pos in right_align_positions(expected, predicted):
        if pos not in result.position_stats:
            result.position_stats[pos] = DigitAccuracy(pos)
        result.position_stats[pos].total += 1
        if exp_c == pred_c and exp_c != "":
            result.position_stats[pos].correct += 1
    
    # Carry tracking
    if has_carry:
        result.carry_total += 1
        if exact:
            result.carry_correct += 1
    
    # Store example
    if len(result.examples) < 10:
        result.examples.append({
            "prompt": prompt,
            "expected": expected,
            "predicted": predicted,
            "correct": exact,
            "has_carry": has_carry,
        })
    
    return exact


def run_benchmark(
    model: NeuroLLM,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
    operations: List[str],
    digit_counts: List[int],
    samples_per_config: int,
) -> BenchmarkResults:
    """Run complete benchmark suite."""
    from datetime import datetime
    
    results = BenchmarkResults(
        model_name="NeuroLLM",
        checkpoint="",
        timestamp=datetime.now().isoformat(),
        device=str(device),
    )
    
    total_time = 0.0
    total_samples = 0
    
    for op in operations:
        for digits in digit_counts:
            key = f"{op}_{digits}d"
            result = OperationResult(operation=op, digit_count=digits)
            
            # Also test with/without carry for addition
            configs = [(None,)] if op != "add" else [(None,), (True,), (False,)]
            
            for force_carry in [c[0] for c in configs]:
                sub_key = key
                if force_carry is True:
                    sub_key = f"{key}_carry"
                elif force_carry is False:
                    sub_key = f"{key}_nocarry"
                
                if force_carry is not None:
                    result = OperationResult(operation=op, digit_count=digits)
                
                for _ in range(samples_per_config):
                    # Generate problem
                    if op == "add":
                        prompt, expected, carry = gen_add(digits, force_carry)
                    elif op == "sub":
                        prompt, expected, carry = gen_sub(digits)
                    elif op == "mul":
                        prompt, expected, carry = gen_mul(digits)
                    else:
                        continue
                    
                    start = time.perf_counter()
                    with torch.no_grad():
                        evaluate_single(model, tokenizer, prompt, expected, carry, result, device)
                    total_time += (time.perf_counter() - start) * 1000
                    total_samples += 1
                
                results.results[sub_key] = result
    
    results.inference_time_ms = total_time / max(total_samples, 1)
    return results


# ============================================================
# REPORTING
# ============================================================

def print_results(results: BenchmarkResults):
    """Print formatted results to console."""
    print("\n" + "=" * 80)
    print("  NEURALLM REASONING BENCHMARK RESULTS")
    print("=" * 80)
    print(f"Device: {results.device}")
    print(f"Avg Inference Time: {results.inference_time_ms:.2f}ms per sample")
    print("=" * 80)
    
    # Group by operation
    ops = defaultdict(list)
    for key, r in results.results.items():
        ops[r.operation].append((key, r))
    
    for op, items in ops.items():
        print(f"\n{'─' * 40}")
        print(f"  {op.upper()}")
        print(f"{'─' * 40}")
        
        for key, r in sorted(items, key=lambda x: (x[1].digit_count, x[0])):
            suffix = ""
            if "_carry" in key:
                suffix = " (with carry)"
            elif "_nocarry" in key:
                suffix = " (no carry)"
            
            print(f"\n  {r.digit_count}-digit{suffix}:")
            print(f"    Exact Match: {r.exact_accuracy:5.1f}% ({r.exact_correct}/{r.total})")
            print(f"    First Digit: {r.first_digit_accuracy:5.1f}%")
            
            if r.carry_total > 0:
                print(f"    Carry Cases: {r.carry_accuracy:5.1f}% ({r.carry_correct}/{r.carry_total})")
            
            # Per-position
            pos_str = " | ".join(
                f"pos{pos}: {acc.accuracy:.0f}%"
                for pos, acc in sorted(r.position_stats.items())
            )
            if pos_str:
                print(f"    Per-Position (R→L): {pos_str}")
            
            # Examples
            if r.examples:
                ex = r.examples[0]
                status = "✓" if ex["correct"] else "✗"
                print(f"    Example: {ex['prompt']}{ex['predicted']} ({ex['expected']}) {status}")
    
    print("\n" + "=" * 80)


# ============================================================
# MAIN
# ============================================================

def load_model(tokenizer: ArithmeticTokenizer, ckpt: str, device: torch.device) -> NeuroLLM:
    """Load model from checkpoint."""
    checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
    config = {}
    if isinstance(checkpoint, dict):
        config = checkpoint.get("config", {})
    
    model_kwargs = {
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
    
    model = NeuroLLM(**model_kwargs).to(device)
    
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="NeuroLLM Reasoning Benchmark Suite")
    parser.add_argument("--ckpt", default="neuro_algo_v5.pt", help="Model checkpoint path")
    parser.add_argument("--samples", type=int, default=100, help="Samples per configuration")
    parser.add_argument("--ops", default="add,sub,mul", help="Operations to test (comma-separated)")
    parser.add_argument("--digits", default="1,2,3", help="Digit counts to test (comma-separated)")
    parser.add_argument("--output", default="reasoning_benchmark_results.json", help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = setup_device()
    tokenizer = ArithmeticTokenizer()
    
    print("Loading model...")
    if not os.path.exists(args.ckpt):
        print(f"Error: Checkpoint not found: {args.ckpt}")
        return
    
    model = load_model(tokenizer, args.ckpt, device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {params:,} parameters")
    
    operations = [op.strip() for op in args.ops.split(",")]
    digit_counts = [int(d.strip()) for d in args.digits.split(",")]
    
    print(f"\nRunning benchmarks...")
    print(f"  Operations: {operations}")
    print(f"  Digit counts: {digit_counts}")
    print(f"  Samples per config: {args.samples}")
    
    results = run_benchmark(
        model=model,
        tokenizer=tokenizer,
        device=device,
        operations=operations,
        digit_counts=digit_counts,
        samples_per_config=args.samples,
    )
    results.checkpoint = args.ckpt
    
    print_results(results)
    
    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(results.to_dict(), f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
