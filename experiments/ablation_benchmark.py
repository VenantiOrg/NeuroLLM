#!/usr/bin/env python3
"""
Ablation benchmark for NeuroLLM.

Compares feature-disabled variants on:
- GSM8K accuracy (subset)
- Arithmetic aux accuracy (calc + trace)
- Generation throughput (tokens/sec during GSM8K eval)
"""

import argparse
import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_dataset

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

from experiments.train_neuro import CharTokenizer, generate_arithmetic_batch


def setup_device():
    try:
        import torch_xla.core.xla_model as xm
        if os.environ.get("COLAB_TPU_ADDR") or os.environ.get("XRT_TPU_CONFIG") or os.environ.get("TPU_NAME"):
            print("Device: TPU (XLA)")
            return xm.xla_device()
    except ImportError:
        pass

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_digits(text: str) -> str:
    return re.sub(r'(?<=\d)\s+(?=\d)', '', text)


def extract_answer(text: str) -> str:
    text = normalize_digits(text)
    patterns = [
        r'####\s*(\d+)',
        r'answer is[:\s]*(\d+)',
        r'=\s*(\d+)$',
        r'(\d+)\s*$',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    numbers = re.findall(r'\d+', text)
    return numbers[-1] if numbers else ""


def apply_ablation(model: NeuroLLM, ablation: str) -> None:
    """Mutate model in-place to disable specific mechanisms."""
    if ablation in ("no_symbolic", "no_symbolic_causal", "no_symbolic_causal_predictive"):
        for layer in model.layers:
            layer.use_symbolic = False

    if ablation in ("no_causal", "no_symbolic_causal", "no_symbolic_causal_predictive"):
        for layer in model.layers:
            layer.use_causal = False

    if ablation in ("no_predictive", "no_symbolic_causal_predictive"):
        for layer in model.layers:
            layer.use_predictive = False

    if ablation in ("no_working", "no_memory"):
        model.working_memory.num_slots = 0
        for layer in model.layers:
            if getattr(layer, "memory", None) is not None:
                layer.memory.num_slots = 0

    if ablation in ("no_episodic", "no_memory"):
        model.episodic_memory.max_episodes = 0

    if ablation == "no_pondering":
        for layer in model.layers:
            layer.max_pondering = 1


def eval_gsm8k(
    model: NeuroLLM,
    tokenizer: CharTokenizer,
    device: torch.device,
    dataset,
    max_gen_tokens: int,
    greedy: bool,
) -> Dict:
    model.eval()
    correct = 0
    total = 0
    start = time.time()

    for item in dataset:
        question = item["question"]
        gold_answer = extract_answer(item["answer"])
        prompt = f"Question: {question}\nAnswer:\n####"

        tokens = tokenizer.encode(prompt, 300)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=device)

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_gen_tokens,
                temperature=0.1,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                do_hebbian=False,
                greedy=greedy,
            )
            response = tokenizer.decode(output[0][len(tokens):])

        pred_answer = extract_answer(response)
        if pred_answer == gold_answer:
            correct += 1
        total += 1

        del output, input_ids

    elapsed = max(1e-6, time.time() - start)
    tokens_generated = total * max_gen_tokens
    return {
        "accuracy": (correct / total * 100) if total else 0.0,
        "correct": correct,
        "total": total,
        "tokens_per_sec": tokens_generated / elapsed,
    }


def eval_aux(
    model: NeuroLLM,
    tokenizer: CharTokenizer,
    device: torch.device,
    batches: int,
    batch_size: int,
    arith_max_digits: int,
    force_symbolic: bool,
    force_causal: bool,
) -> Dict:
    model.eval()
    calc_correct = 0
    calc_total = 0
    trace_correct = 0
    trace_total = 0

    with torch.no_grad():
        for _ in range(batches):
            batch = generate_arithmetic_batch(
                tokenizer=tokenizer,
                batch_size=batch_size,
                max_len=64,
                max_digits=arith_max_digits,
                ops=["+", "-"],
                calc_max_digits=model.calc_max_digits,
            )
            input_ids = batch["input_ids"].to(device)
            calc_targets = batch["calc_targets"].to(device)
            trace_targets = batch["trace_targets"].to(device)

            _, aux = model(
                input_ids,
                return_aux=True,
                force_symbolic=force_symbolic,
                force_causal=force_causal,
            )

            calc_pred = aux["calc_logits"].argmax(dim=-1)
            trace_pred = aux["trace_logits"].argmax(dim=-1)

            calc_correct += (calc_pred == calc_targets).sum().item()
            calc_total += calc_targets.numel()
            trace_correct += (trace_pred == trace_targets).sum().item()
            trace_total += trace_targets.numel()

    return {
        "calc_digit_acc": calc_correct / max(1, calc_total),
        "trace_digit_acc": trace_correct / max(1, trace_total),
    }


def load_gsm8k_subset(max_samples: int):
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if max_samples and max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    return dataset


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="neuro_finetuned.pt")
    parser.add_argument("--max_samples", type=int, default=50)
    parser.add_argument("--max_gen_tokens", type=int, default=60)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--aux_batches", type=int, default=5)
    parser.add_argument("--aux_batch_size", type=int, default=64)
    parser.add_argument("--aux_max_digits", type=int, default=3)
    parser.add_argument("--force_symbolic_aux", action="store_true")
    parser.add_argument("--force_causal_aux", action="store_true")
    parser.add_argument("--output", default="ablation_results.json")
    parser.add_argument(
        "--ablations",
        default="full,no_symbolic,no_causal,no_predictive,no_memory,no_pondering,no_symbolic_causal",
    )
    args = parser.parse_args()

    device = setup_device()
    tokenizer = CharTokenizer()
    dataset = load_gsm8k_subset(args.max_samples)

    ablations = [a.strip() for a in args.ablations.split(",") if a.strip()]
    results = {
        "checkpoint": args.checkpoint,
        "device": str(device),
        "max_samples": len(dataset),
        "ablations": [],
    }

    for ablation in ablations:
        print(f"\n== Ablation: {ablation} ==")
        model = NeuroLLM.load(args.checkpoint, device).to(device)
        apply_ablation(model, ablation)

        gsm8k = eval_gsm8k(
            model,
            tokenizer,
            device,
            dataset,
            args.max_gen_tokens,
            args.greedy,
        )
        aux = eval_aux(
            model,
            tokenizer,
            device,
            batches=args.aux_batches,
            batch_size=args.aux_batch_size,
            arith_max_digits=args.aux_max_digits,
            force_symbolic=args.force_symbolic_aux,
            force_causal=args.force_causal_aux,
        )

        entry = {
            "ablation": ablation,
            "gsm8k": gsm8k,
            "aux": aux,
        }
        results["ablations"].append(entry)
        print(
            f"  GSM8K: {gsm8k['accuracy']:.2f}% "
            f"({gsm8k['correct']}/{gsm8k['total']}), "
            f"{gsm8k['tokens_per_sec']:.1f} tok/s"
        )
        print(
            f"  Aux: calc={aux['calc_digit_acc']:.3f} "
            f"trace={aux['trace_digit_acc']:.3f}"
        )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    run()
