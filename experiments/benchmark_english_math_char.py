#!/usr/bin/env python3
"""
Benchmark a char-level English+math DendriticLLM checkpoint.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, Tuple

import torch

from experiments.train_english import (
    END_TOKEN,
    HIGH_SCHOOL_STAGES,
    generate_english_problem,
    normalize_text,
)
from neurallm.models.dendritic_llm import DendriticLLM


def load_checkpoint(path: Path, device: torch.device) -> Tuple[dict, dict, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state") or checkpoint.get("model_state_dict") or checkpoint
        config = checkpoint.get("config", {})
        tokenizer = checkpoint.get("tokenizer", {})
        return state, config, tokenizer
    return checkpoint, {}, {}


def build_tokenizer(ckpt_tok: dict):
    id_to_token = ckpt_tok.get("id_to_token")
    if not id_to_token:
        raise ValueError("Checkpoint missing tokenizer id_to_token.")
    vocab = {t: i for i, t in enumerate(id_to_token)}
    pad_id = vocab.get("<pad>", 0)
    eos_id = vocab.get("<eos>", 1)
    return id_to_token, vocab, pad_id, eos_id


def encode(text: str, vocab: dict, pad_id: int) -> list:
    return [vocab.get(ch, pad_id) for ch in text]


def decode(ids: list, id_to_token: list, pad_id: int, eos_id: int) -> str:
    return "".join(id_to_token[i] for i in ids if i not in (pad_id, eos_id))


def generate_text(
    model: DendriticLLM,
    prompt: str,
    vocab: dict,
    pad_id: int,
    eos_id: int,
    id_to_token: list,
    max_new: int,
) -> str:
    ids = torch.tensor([encode(prompt, vocab, pad_id)], dtype=torch.long, device=next(model.parameters()).device)
    out = model.generate(
        ids,
        max_new_tokens=max_new,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        repetition_penalty=1.0,
        stop_token_id=eos_id,
        pad_token_id=pad_id,
    )
    return decode(out[0].tolist(), id_to_token, pad_id, eos_id)


def extract_answer(text: str, prompt: str) -> str:
    if prompt in text:
        answer = text.split(prompt, 1)[1]
    else:
        answer = text
    if END_TOKEN in answer:
        answer = answer.split(END_TOKEN, 1)[0]
    return answer.strip()


def parse_digits(answer: str) -> str:
    match = re.match(r"\s*([0-9]+)", answer)
    return match.group(1) if match else ""


def sample_number(digits: int) -> int:
    if digits <= 1:
        return random.randint(0, 9)
    low = 10 ** (digits - 1)
    high = (10 ** digits) - 1
    return random.randint(low, high)


def bench_math(
    model: DendriticLLM,
    vocab: dict,
    pad_id: int,
    eos_id: int,
    id_to_token: list,
    samples: int,
    digit_range: Tuple[int, int],
    mul_max_digits: int,
) -> Dict:
    tasks = ["add", "sub", "mul"]
    results = {}
    model.force_eos_after_math = True

    for task in tasks:
        correct = 0
        for _ in range(samples):
            digits = random.randint(digit_range[0], digit_range[1])
            a = sample_number(digits)
            if task == "add":
                b = sample_number(digits)
                prompt = f"What is {a}+{b}="
                expected = str(a + b)
            elif task == "sub":
                b = sample_number(digits)
                if a < b:
                    a, b = b, a
                prompt = f"Compute {a}-{b}="
                expected = str(a - b)
            else:
                b = sample_number(random.randint(1, mul_max_digits))
                prompt = f"What is {a}*{b}="
                expected = str(a * b)

            full = generate_text(
                model,
                prompt,
                vocab,
                pad_id,
                eos_id,
                id_to_token,
                max_new=max(8, len(expected) + 2),
            )
            answer = extract_answer(full, prompt)
            pred = parse_digits(answer)
            if pred == expected:
                correct += 1
        results[task] = {
            "accuracy": correct / samples if samples else 0.0,
            "correct": correct,
            "total": samples,
        }
    return results


def bench_high_school(
    model: DendriticLLM,
    vocab: dict,
    pad_id: int,
    eos_id: int,
    id_to_token: list,
    samples: int,
) -> Dict:
    results = {}
    model.force_eos_after_math = False
    device = next(model.parameters()).device
    mcq_candidates = ["A", "B", "C", "D"]
    mcq_token_lists = [encode(letter, vocab, pad_id) for letter in mcq_candidates]

    for stage in HIGH_SCHOOL_STAGES:
        correct = 0
        for _ in range(samples):
            prompt, gold, _ = generate_english_problem(stage)
            if gold.strip().upper() in {"A", "B", "C", "D"}:
                prompt_ids = encode(prompt, vocab, pad_id)
                if len(prompt_ids) > model.max_seq_len - 1:
                    prompt_ids = prompt_ids[-(model.max_seq_len - 1):]
                prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                best_idx, _scores = model.select_mcq(prompt_tensor, mcq_token_lists, normalize=True)
                pred = mcq_candidates[best_idx] if best_idx >= 0 else ""
                is_correct = pred == gold.strip().upper()
            else:
                full = generate_text(
                    model,
                    prompt,
                    vocab,
                    pad_id,
                    eos_id,
                    id_to_token,
                    max_new=32,
                )
                answer = extract_answer(full, prompt)
                pred = normalize_text(answer, lower=True, strip_punct=True)
                gold_norm = normalize_text(gold, lower=True, strip_punct=True)
                is_correct = pred == gold_norm
            if is_correct:
                correct += 1
        results[stage] = {
            "accuracy": correct / samples if samples else 0.0,
            "correct": correct,
            "total": samples,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--math-samples", type=int, default=50)
    parser.add_argument("--hs-samples", type=int, default=20)
    parser.add_argument("--digit-range", default="1-6")
    parser.add_argument("--mul-max-digits", type=int, default=3)
    parser.add_argument("--output", default="english_math_char_benchmark.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    state, config, ckpt_tok = load_checkpoint(ckpt_path, device)
    id_to_token, vocab, pad_id, eos_id = build_tokenizer(ckpt_tok)

    model = DendriticLLM(**config).to(device)
    if isinstance(state, dict) and "freqs_cis" in state:
        state = dict(state)
        state.pop("freqs_cis", None)
    model.load_state_dict(state, strict=False)
    model.eval()

    if "-" in args.digit_range:
        a, b = args.digit_range.split("-")
        digit_range = (int(a), int(b))
    else:
        d = int(args.digit_range)
        digit_range = (d, d)

    random.seed(0)

    results = {
        "checkpoint": str(ckpt_path),
        "math": bench_math(
            model,
            vocab,
            pad_id,
            eos_id,
            id_to_token,
            args.math_samples,
            digit_range,
            args.mul_max_digits,
        ),
        "high_school": bench_high_school(
            model,
            vocab,
            pad_id,
            eos_id,
            id_to_token,
            args.hs_samples,
        ),
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
