#!/usr/bin/env python3
"""
Create GSM8K + synthetic arithmetic mixes with a ratio schedule per epoch.

Outputs JSONL files compatible with train_neuro.py (question/answer fields).
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import List, Dict


def extract_gsm8k_answer(answer_text: str) -> str:
    match = re.search(r'####\s*(\d+)', answer_text)
    if match:
        return match.group(1)
    numbers = re.findall(r'\d+', answer_text)
    return numbers[-1] if numbers else ""


def sample_number(num_digits: int) -> int:
    if num_digits <= 1:
        return random.randint(0, 9)
    low = 10 ** (num_digits - 1)
    high = (10 ** num_digits) - 1
    return random.randint(low, high)


def generate_arith_sample(max_digits: int, ops: List[str]) -> Dict[str, str]:
    op = random.choice(ops) if ops else "+"
    if op not in {"+", "-"}:
        op = "+"

    a = sample_number(random.randint(1, max_digits))
    b = sample_number(random.randint(1, max_digits))
    if op == "-" and a < b:
        a, b = b, a

    answer = a + b if op == "+" else a - b
    question = f"What is {a} {op} {b}?"
    return {
        "question": question,
        "answer": f"#### {answer}",
    }


def load_gsm8k(path: Path, answer_only: bool) -> List[Dict[str, str]]:
    records = []
    with open(path, "r") as f:
        for line in f:
            row = json.loads(line)
            question = row.get("question", "")
            answer = row.get("answer", "")
            if answer_only:
                final = extract_gsm8k_answer(answer)
                if final:
                    answer = f"#### {final}"
            records.append({"question": question, "answer": answer})
    return records


def mix_records(
    gsm8k: List[Dict[str, str]],
    max_digits: int,
    ops: List[str],
    ratio: float,
) -> List[Dict[str, str]]:
    ratio = max(0.0, min(0.95, ratio))
    base = len(gsm8k)
    if ratio <= 0:
        return list(gsm8k)
    arith_count = int(round((ratio / max(1e-9, (1 - ratio))) * base))
    arith_samples = [generate_arith_sample(max_digits, ops) for _ in range(arith_count)]
    combined = list(gsm8k) + arith_samples
    random.shuffle(combined)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="experiments/data/gsm8k_train.jsonl",
        help="Path to GSM8K train jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="experiments/data",
        help="Directory to write mixed datasets",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--ratio_start", type=float, default=0.2)
    parser.add_argument("--ratio_end", type=float, default=None)
    parser.add_argument("--max_digits", type=int, default=3)
    parser.add_argument("--ops", type=str, default="+,-")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--answer_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reduce GSM8K answers to #### final format",
    )
    parser.add_argument(
        "--output_pattern",
        default="gsm8k_mixed_epoch{epoch}.jsonl",
        help="Filename pattern for multi-epoch output",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    ops = [op.strip() for op in args.ops.split(",") if op.strip()]
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gsm8k = load_gsm8k(input_path, answer_only=args.answer_only)
    if not gsm8k:
        print("No GSM8K records found.")
        return

    ratio_end = args.ratio_end if args.ratio_end is not None else args.ratio_start

    for epoch in range(1, args.epochs + 1):
        if args.epochs > 1:
            t = (epoch - 1) / max(1, args.epochs - 1)
            ratio = args.ratio_start + (ratio_end - args.ratio_start) * t
            filename = args.output_pattern.format(epoch=epoch)
        else:
            ratio = args.ratio_start
            filename = "gsm8k_mixed.jsonl"

        mixed = mix_records(gsm8k, args.max_digits, ops, ratio)
        out_path = output_dir / filename
        with open(out_path, "w") as f:
            for row in mixed:
                f.write(json.dumps(row) + "\n")

        print(
            f"Epoch {epoch}: ratio={ratio:.2f} "
            f"total={len(mixed)} output={out_path}"
        )


if __name__ == "__main__":
    main()
