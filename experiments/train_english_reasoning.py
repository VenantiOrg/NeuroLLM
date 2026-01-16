#!/usr/bin/env python3
"""
English reasoning micro-trainer with symbolic heads.

Tasks:
  - logic: chain rules "alice > bob , bob > carol , alice > ? ="
  - analogy: "[ alice > bob ] , [ carol > ? ] ="
  - grammar: "alice VERB =" -> "is/are"
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import greedy_generate, setup_device
from neurallm.models.dendritic_llm import DendriticLLM


class EnglishReasoningTokenizer:
    def __init__(self):
        tokens = [
            "<pad>", "<eos>",
            "?", "=", ",", "[", "]", ">", "VERB",
            "is", "are",
            "alice", "bob", "carol", "dave", "erin",
            "frank", "grace", "heidi", "ivy", "judy",
        ]
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.pad_id = self.vocab["<pad>"]
        self.eos_id = self.vocab["<eos>"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> List[int]:
        tokens = text.strip().split()
        return [self.vocab[t] for t in tokens]

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for idx in ids:
            if idx in (self.pad_id, self.eos_id):
                continue
            tokens.append(self.id_to_token.get(idx, ""))
        return " ".join(tokens)


def gen_logic(symbols: List[str], chain_len: int) -> Tuple[str, str]:
    chain = random.sample(symbols, chain_len + 1)
    rules = [f"{chain[i]} > {chain[i+1]}" for i in range(chain_len)]
    prompt = " , ".join(rules) + f" , {chain[0]} > ? ="
    return prompt, chain[-1]


def gen_analogy(symbols: List[str]) -> Tuple[str, str]:
    a = random.randint(0, 9)
    b = random.randint(0, 9)
    c = random.randint(0, 9)
    delta = (b - a) % 10
    ans = (c + delta) % 10
    prompt = f"[ {symbols[a]} > {symbols[b]} ] , [ {symbols[c]} > ? ] ="
    return prompt, symbols[ans]


def gen_grammar(symbols: List[str]) -> Tuple[str, str]:
    idx = random.randint(0, 9)
    subj = symbols[idx]
    verb = "is" if idx % 2 == 1 else "are"
    prompt = f"{subj} VERB ="
    return prompt, verb


def build_batch(
    tokenizer: EnglishReasoningTokenizer,
    tasks: List[str],
    symbols: List[str],
    batch_size: int,
    chain_range: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    prompts = []
    answers = []

    for _ in range(batch_size):
        task = random.choice(tasks)
        if task == "logic":
            chain_len = random.randint(chain_range[0], chain_range[1])
            prompt, answer = gen_logic(symbols, chain_len)
        elif task == "analogy":
            prompt, answer = gen_analogy(symbols)
        else:
            prompt, answer = gen_grammar(symbols)
        prompts.append(prompt)
        answers.append(answer)

    sequences = []
    labels = []
    max_len = 0
    eq_token = tokenizer.vocab["="]

    for prompt, answer in zip(prompts, answers):
        full = f"{prompt} {answer} <eos>"
        ids = tokenizer.encode(full)
        eq_pos = ids.index(eq_token)
        inp = ids[:-1]
        lbl = ids[1:]
        lbl = [(-100 if i < eq_pos else t) for i, t in enumerate(lbl)]
        sequences.append(inp)
        labels.append(lbl)
        max_len = max(max_len, len(inp))

    padded_inputs = []
    padded_labels = []
    for inp, lbl in zip(sequences, labels):
        pad_len = max_len - len(inp)
        padded_inputs.append(inp + [tokenizer.pad_id] * pad_len)
        padded_labels.append(lbl + [-100] * pad_len)

    return (
        torch.tensor(padded_inputs, dtype=torch.long),
        torch.tensor(padded_labels, dtype=torch.long),
    )


def eval_tasks(
    model: DendriticLLM,
    tokenizer: EnglishReasoningTokenizer,
    device: torch.device,
    tasks: List[str],
    symbols: List[str],
    chain_range: Tuple[int, int],
    samples: int,
) -> dict:
    results = {}
    for task in tasks:
        correct = 0
        total = 0
        for _ in range(samples):
            if task == "logic":
                chain_len = random.randint(chain_range[0], chain_range[1])
                prompt, answer = gen_logic(symbols, chain_len)
            elif task == "analogy":
                prompt, answer = gen_analogy(symbols)
            else:
                prompt, answer = gen_grammar(symbols)
            p_ids = tokenizer.encode(prompt)
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
            if hasattr(model, "reset_state"):
                model.reset_state()
            out = greedy_generate(model, p_tensor, max_new=4, eos_id=tokenizer.eos_id)
            pred_ids = out[0, len(p_ids):].tolist()
            if tokenizer.eos_id in pred_ids:
                pred_ids = pred_ids[:pred_ids.index(tokenizer.eos_id)]
            answer_ids = tokenizer.encode(answer)
            if pred_ids[:len(answer_ids)] == answer_ids:
                correct += 1
            total += 1
        results[task] = {
            "accuracy": (correct / total) if total else 0.0,
            "correct": correct,
            "total": total,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--tasks", default="logic,analogy,grammar")
    parser.add_argument("--chain-range", default="2-4")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", default="checkpoints/english_reasoning.pt")
    parser.add_argument("--output", default="english_reasoning_results.json")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = EnglishReasoningTokenizer()
    device = setup_device()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    symbol_tokens = [
        "alice", "bob", "carol", "dave", "erin",
        "frank", "grace", "heidi", "ivy", "judy",
    ]
    symbol_start = tokenizer.vocab[symbol_tokens[0]]
    symbol_end = tokenizer.vocab[symbol_tokens[-1]]

    chain_min, chain_max = [int(x) for x in args.chain_range.split("-")]

    model = DendriticLLM(
        vocab_size=tokenizer.vocab_size,
        dim=args.dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        dynamic=False,
        mlp_type="standard",
        use_standard_attention=True,
        use_predictive=False,
        use_symbolic=False,
        use_causal=False,
        eq_token_id=tokenizer.vocab["="],
        eos_token_id=tokenizer.eos_id,
        use_logic_head=True,
        use_analogy_head=True,
        use_grammar_head=True,
        logic_rel_token_id=tokenizer.vocab[">"],
        logic_query_token_id=tokenizer.vocab["?"],
        logic_sep_token_id=tokenizer.vocab[","],
        logic_eq_token_id=tokenizer.vocab["="],
        logic_symbol_start=symbol_start,
        logic_symbol_end=symbol_end,
        analogy_open_token_id=tokenizer.vocab["["],
        analogy_close_token_id=tokenizer.vocab["]"],
        analogy_rel_token_id=tokenizer.vocab[">"],
        analogy_query_token_id=tokenizer.vocab["?"],
        analogy_sep_token_id=tokenizer.vocab[","],
        analogy_eq_token_id=tokenizer.vocab["="],
        grammar_marker_token_id=tokenizer.vocab["VERB"],
        grammar_eq_token_id=tokenizer.vocab["="],
        grammar_is_tokens=[tokenizer.vocab["is"]],
        grammar_are_tokens=[tokenizer.vocab["are"]],
        digit_token_start=symbol_start,
        digit_token_end=symbol_end,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    if args.eval_only:
        model.eval()
        results = eval_tasks(
            model,
            tokenizer,
            device,
            tasks,
            symbol_tokens,
            (chain_min, chain_max),
            args.samples,
        )
        print(json.dumps(results, indent=2))
        return

    model.train()
    start = time.time()
    for step in range(1, args.steps + 1):
        inputs, labels = build_batch(
            tokenizer,
            tasks,
            symbol_tokens,
            args.batch_size,
            (chain_min, chain_max),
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

        if step % args.eval_every == 0 or step == 1:
            model.eval()
            results = eval_tasks(
                model,
                tokenizer,
                device,
                tasks,
                symbol_tokens,
                (chain_min, chain_max),
                max(10, args.samples // 5),
            )
            print(f"step {step:04d} loss={loss.item():.4f} eval={results}")
            model.train()

    elapsed = time.time() - start
    model.eval()
    results = eval_tasks(
        model,
        tokenizer,
        device,
        tasks,
        symbol_tokens,
        (chain_min, chain_max),
        args.samples,
    )

    ckpt = {
        "model_state": model.state_dict(),
        "config": {
            "vocab_size": tokenizer.vocab_size,
            "dim": args.dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "max_seq_len": args.max_seq_len,
            "dynamic": False,
            "mlp_type": "standard",
            "use_standard_attention": True,
            "use_predictive": False,
            "use_symbolic": False,
            "use_causal": False,
            "eq_token_id": tokenizer.vocab["="],
            "eos_token_id": tokenizer.eos_id,
            "use_logic_head": True,
            "use_analogy_head": True,
            "use_grammar_head": True,
            "logic_rel_token_id": tokenizer.vocab[">"],
            "logic_query_token_id": tokenizer.vocab["?"],
            "logic_sep_token_id": tokenizer.vocab[","],
            "logic_eq_token_id": tokenizer.vocab["="],
            "logic_symbol_start": symbol_start,
            "logic_symbol_end": symbol_end,
            "analogy_open_token_id": tokenizer.vocab["["],
            "analogy_close_token_id": tokenizer.vocab["]"],
            "analogy_rel_token_id": tokenizer.vocab[">"],
            "analogy_query_token_id": tokenizer.vocab["?"],
            "analogy_sep_token_id": tokenizer.vocab[","],
            "analogy_eq_token_id": tokenizer.vocab["="],
            "grammar_marker_token_id": tokenizer.vocab["VERB"],
            "grammar_eq_token_id": tokenizer.vocab["="],
            "grammar_is_tokens": [tokenizer.vocab["is"]],
            "grammar_are_tokens": [tokenizer.vocab["are"]],
            "digit_token_start": symbol_start,
            "digit_token_end": symbol_end,
        },
        "tokenizer": {
            "id_to_token": tokenizer.id_to_token,
        },
        "metrics": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "elapsed_sec": elapsed,
        },
        "results": results,
    }
    torch.save(ckpt, args.checkpoint)

    output = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "tasks": tasks,
        "chain_range": args.chain_range,
        "samples": args.samples,
        "elapsed_sec": elapsed,
        "results": results,
        "checkpoint": args.checkpoint,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
