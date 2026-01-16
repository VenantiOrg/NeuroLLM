#!/usr/bin/env python3
"""
Micro-train DendriticLLM and verify novel reasoning (length extrapolation).

Usage:
  python3.11 experiments/micro_train_verify.py --steps 200 --samples 100
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import ArithmeticTokenizer, setup_device
from experiments.eval_novel_reasoning import eval_length_extrapolation, parse_range, _add_with_carry, _reverse_digits
from neurallm.models.dendritic_llm import DendriticLLM


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)


def sample_number(num_digits: int) -> int:
    if num_digits <= 1:
        return random.randint(0, 9)
    low = 10 ** (num_digits - 1)
    high = (10 ** num_digits) - 1
    return random.randint(low, high)


def gen_add(digits: int, reverse_add: bool, include_carry: bool) -> Tuple[str, str, str]:
    a = sample_number(digits)
    b = sample_number(digits)
    if reverse_add:
        prompt = f"{_reverse_digits(a)}+{_reverse_digits(b)}="
        sum_rev, carry_rev = _add_with_carry(a, b)
        expected = f"{sum_rev},{carry_rev}" if include_carry else sum_rev
        return prompt, expected, "="
    return f"{a}+{b}=", str(a + b), "="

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


def gen_sub(
    digits: int,
    reverse_sub: bool,
    include_borrow: bool,
) -> Tuple[str, str, str]:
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
        return prompt, expected, "="
    if include_borrow:
        result_rev, borrow_rev = _sub_with_borrow(a, b)
        result_raw = result_rev[::-1]
        borrow_raw = borrow_rev[::-1]
        trim = 0
        while trim < len(result_raw) - 1 and result_raw[trim] == "0":
            trim += 1
        result = result_raw[trim:]
        borrow = borrow_raw[trim:]
        return f"{a}-{b}=", f"{result},{borrow}", "="
    return f"{a}-{b}=", str(a - b), "="


def gen_mul(digits: int, reverse_mul: bool, mul_b_digits: int) -> Tuple[str, str, str]:
    a = sample_number(digits)
    b_digits = min(digits, mul_b_digits) if mul_b_digits > 0 else digits
    b = sample_number(b_digits)
    if reverse_mul:
        prompt = f"{_reverse_digits(a)}*{_reverse_digits(b)}="
        expected = _reverse_digits(a * b)
        return prompt, expected, "="
    return f"{a}*{b}=", str(a * b), "="

def gen_logic(chain_len: int) -> Tuple[str, str, str]:
    symbols = list(range(10))
    chain = random.sample(symbols, chain_len + 1)
    rules = [f"{chain[i]}>{chain[i+1]}" for i in range(chain_len)]
    prompt = ",".join(rules) + f",{chain[0]}>?="
    expected = str(chain[-1])
    return prompt, expected, "="


def gen_analogy(_: int) -> Tuple[str, str, str]:
    a = random.randint(0, 9)
    b = random.randint(0, 9)
    c = random.randint(0, 9)
    delta = (b - a) % 10
    ans = (c + delta) % 10
    prompt = f"[{a}>{b}],[{c}>?]="
    expected = str(ans)
    return prompt, expected, "="


def gen_grammar(_: int) -> Tuple[str, str, str]:
    subj = random.randint(0, 9)
    verb = "is" if subj % 2 == 1 else "are"
    prompt = f"{subj}v="
    return prompt, verb, "="


def gen_reverse(length: int) -> Tuple[str, str, str]:
    seq = ''.join(str(random.randint(0, 9)) for _ in range(length))
    return f"{seq}<", seq[::-1], "<"


def gen_sort(length: int) -> Tuple[str, str, str]:
    items = [random.randint(0, 9) for _ in range(length)]
    prompt = "[" + ",".join(str(x) for x in items) + "]="
    expected = "[" + ",".join(str(x) for x in sorted(items)) + "]"
    return prompt, expected, "="


def build_batch(
    tokenizer: ArithmeticTokenizer,
    batch_size: int,
    tasks: List[str],
    digit_range: Tuple[int, int],
    len_range: Tuple[int, int],
    reverse_add: bool,
    include_carry: bool,
    reverse_sub: bool,
    include_borrow: bool,
    reverse_mul: bool,
    mul_b_digits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    prompts = []
    answers = []
    delims = []

    for _ in range(batch_size):
        task = random.choice(tasks)
        if task in {"add", "sub", "mul"}:
            digits = random.randint(digit_range[0], digit_range[1])
            if task == "add":
                prompt, answer, delim = gen_add(digits, reverse_add=reverse_add, include_carry=include_carry)
            elif task == "sub":
                prompt, answer, delim = gen_sub(
                    digits,
                    reverse_sub=reverse_sub,
                    include_borrow=include_borrow,
                )
            else:
                prompt, answer, delim = gen_mul(
                    digits,
                    reverse_mul=reverse_mul,
                    mul_b_digits=mul_b_digits,
                )
        elif task == "logic":
            chain_len = random.randint(digit_range[0], digit_range[1])
            prompt, answer, delim = gen_logic(chain_len)
        elif task == "analogy":
            prompt, answer, delim = gen_analogy(0)
        elif task == "grammar":
            prompt, answer, delim = gen_grammar(0)
        elif task == "reverse":
            length = random.randint(len_range[0], len_range[1])
            prompt, answer, delim = gen_reverse(length)
        else:
            length = random.randint(len_range[0], len_range[1])
            prompt, answer, delim = gen_sort(length)

        prompts.append(prompt)
        answers.append(answer)
        delims.append(delim)

    sequences = []
    labels = []
    max_len = 0

    for prompt, answer, delim in zip(prompts, answers, delims):
        full = prompt + answer + "<eos>"
        ids = tokenizer.encode(full)
        if delim == "=":
            delim_idx = prompt.index("=")
            delim_token = tokenizer.encode("=")[0]
        else:
            delim_idx = prompt.index("<")
            delim_token = tokenizer.encode("<")[0]

        # Find delimiter token position in ids.
        delim_pos = ids.index(delim_token)

        # Shifted inputs/labels.
        inp = ids[:-1]
        lbl = ids[1:]

        # Mask labels before delimiter.
        lbl = [(-100 if i < delim_pos else t) for i, t in enumerate(lbl)]

        sequences.append(inp)
        labels.append(lbl)
        max_len = max(max_len, len(inp))

    # Pad to max_len
    pad_id = tokenizer.pad_id
    padded_inputs = []
    padded_labels = []
    for inp, lbl in zip(sequences, labels):
        pad_len = max_len - len(inp)
        padded_inputs.append(inp + [pad_id] * pad_len)
        padded_labels.append(lbl + [-100] * pad_len)

    return (
        torch.tensor(padded_inputs, dtype=torch.long),
        torch.tensor(padded_labels, dtype=torch.long),
    )


def parse_curriculum(spec: Optional[str]) -> List[Tuple[Tuple[int, int], int]]:
    if not spec:
        return []
    stages = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        digits_part, steps_part = part.split(":")
        stages.append((parse_range(digits_part), int(steps_part)))
    return stages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--memory-slots", type=int, default=8)
    parser.add_argument("--episodic-size", type=int, default=0)
    parser.add_argument("--use-predictive", action="store_true")
    parser.add_argument("--use-carry-head", action="store_true")
    parser.add_argument("--use-borrow-head", action="store_true")
    parser.add_argument("--use-mul-head", action="store_true")
    parser.add_argument("--use-logic-head", action="store_true")
    parser.add_argument("--use-analogy-head", action="store_true")
    parser.add_argument("--use-grammar-head", action="store_true")
    parser.add_argument("--tasks", default="add,sub,reverse,sort")
    parser.add_argument("--reverse-add", action="store_true")
    parser.add_argument("--include-carry", action="store_true")
    parser.add_argument("--reverse-sub", action="store_true")
    parser.add_argument("--include-borrow", action="store_true")
    parser.add_argument("--reverse-mul", action="store_true")
    parser.add_argument("--mul-b-digits", type=int, default=2)
    parser.add_argument("--train-digits", default="1-2")
    parser.add_argument("--test-digits", default="3-4")
    parser.add_argument("--train-len", default="3-5")
    parser.add_argument("--test-len", default="6-8")
    parser.add_argument("--curriculum", default=None)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="micro_train_results.json")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = setup_device()
    tokenizer = ArithmeticTokenizer()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    reverse_add = args.reverse_add
    include_carry = args.include_carry
    reverse_sub = args.reverse_sub
    include_borrow = args.include_borrow
    reverse_mul = args.reverse_mul
    mul_b_digits = args.mul_b_digits
    use_logic_head = args.use_logic_head
    use_analogy_head = args.use_analogy_head
    use_grammar_head = args.use_grammar_head

    model = DendriticLLM(
        vocab_size=tokenizer.vocab_size,
        dim=args.dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        memory_slots=args.memory_slots,
        episodic_size=args.episodic_size,
        use_predictive=args.use_predictive,
        use_symbolic=False,
        use_causal=False,
        dynamic=False,
        dropout=0.0,
        use_carry_head=args.use_carry_head,
        use_borrow_head=args.use_borrow_head,
        use_mul_head=args.use_mul_head,
        use_logic_head=use_logic_head,
        use_analogy_head=use_analogy_head,
        use_grammar_head=use_grammar_head,
        reverse_add=reverse_add,
        include_carry=include_carry,
        reverse_sub=reverse_sub,
        include_borrow=include_borrow,
        reverse_mul=reverse_mul,
        eos_token_id=tokenizer.eos_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    train_digits = parse_range(args.train_digits)
    train_len = parse_range(args.train_len)
    curriculum = parse_curriculum(args.curriculum)
    if curriculum:
        stages = []
        cumulative = 0
        for digits_range, stage_steps in curriculum:
            cumulative += stage_steps
            stages.append((cumulative, digits_range))
        total_steps = stages[-1][0]
    else:
        stages = []
        total_steps = args.steps

    start = time.time()
    stage_idx = 0
    for step in range(1, total_steps + 1):
        if stages:
            while stage_idx < len(stages) and step > stages[stage_idx][0]:
                stage_idx += 1
            digit_range = stages[min(stage_idx, len(stages) - 1)][1]
        else:
            digit_range = train_digits

        inputs, labels = build_batch(
            tokenizer,
            args.batch_size,
            tasks,
            digit_range,
            train_len,
            reverse_add,
            include_carry,
            reverse_sub,
            include_borrow,
            reverse_mul,
            mul_b_digits,
        )
        inputs = inputs.to(device)
        labels = labels.to(device)

        if hasattr(model, "reset_state"):
            model.reset_state()

        logits = model(inputs)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0 or step == 1:
            if stages:
                print(f"step {step:04d} loss={loss.item():.4f} digits={digit_range[0]}-{digit_range[1]}")
            else:
                print(f"step {step:04d} loss={loss.item():.4f}")

    elapsed = time.time() - start

    model.eval()
    eval_results = eval_length_extrapolation(
        model,
        tokenizer,
        device,
        args.samples,
        parse_range(args.train_digits),
        parse_range(args.test_digits),
        parse_range(args.train_len),
        parse_range(args.test_len),
        task_names=tasks,
        reverse_add=reverse_add,
        include_carry=include_carry,
        reverse_sub=reverse_sub,
        include_borrow=include_borrow,
        reverse_mul=reverse_mul,
        mul_b_digits=mul_b_digits,
    )

    results = {
        "steps": total_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "model": {
            "dim": args.dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "max_seq_len": args.max_seq_len,
            "memory_slots": args.memory_slots,
            "episodic_size": args.episodic_size,
            "use_predictive": args.use_predictive,
            "use_carry_head": args.use_carry_head,
            "use_borrow_head": args.use_borrow_head,
            "eos_token_id": tokenizer.eos_id,
            "include_borrow": include_borrow,
            "use_mul_head": args.use_mul_head,
            "reverse_mul": reverse_mul,
            "mul_b_digits": mul_b_digits,
            "use_logic_head": use_logic_head,
            "use_analogy_head": use_analogy_head,
            "use_grammar_head": use_grammar_head,
        },
        "tasks": tasks,
        "train_digits": args.train_digits,
        "test_digits": args.test_digits,
        "train_len": args.train_len,
        "test_len": args.test_len,
        "curriculum": args.curriculum,
        "reverse_add": reverse_add,
        "include_carry": include_carry,
        "reverse_sub": reverse_sub,
        "include_borrow": include_borrow,
        "reverse_mul": reverse_mul,
        "mul_b_digits": mul_b_digits,
        "use_logic_head": use_logic_head,
        "use_analogy_head": use_analogy_head,
        "use_grammar_head": use_grammar_head,
        "samples": args.samples,
        "elapsed_sec": elapsed,
        "length_extrapolation": eval_results,
    }

    if args.checkpoint:
        ckpt = {
            "model_state": model.state_dict(),
            "config": {
                "vocab_size": tokenizer.vocab_size,
                "dim": args.dim,
                "num_layers": args.num_layers,
                "num_heads": args.num_heads,
                "max_seq_len": args.max_seq_len,
                "memory_slots": args.memory_slots,
                "episodic_size": args.episodic_size,
                "use_carry_head": args.use_carry_head,
                "use_borrow_head": args.use_borrow_head,
                "use_mul_head": args.use_mul_head,
                "use_logic_head": use_logic_head,
                "use_analogy_head": use_analogy_head,
                "use_grammar_head": use_grammar_head,
                "reverse_add": reverse_add,
                "include_carry": include_carry,
                "reverse_sub": reverse_sub,
                "include_borrow": include_borrow,
                "reverse_mul": reverse_mul,
                "mul_b_digits": mul_b_digits,
                "eos_token_id": tokenizer.eos_id,
            },
        }
        torch.save(ckpt, args.checkpoint)
        results["checkpoint"] = args.checkpoint

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
