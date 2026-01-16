#!/usr/bin/env python3
"""
Char-level English + math training with dendritic arithmetic heads.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import setup_device
from experiments.train_english import END_TOKEN, ENGLISH_STAGES, HIGH_SCHOOL_STAGES, generate_english_problem
from neurallm.models.dendritic_llm import DendriticLLM


class CharTokenizer:
    def __init__(self, text: str, extra_chars: str = ""):
        vocab = sorted(set(text + extra_chars))
        self.id_to_token = ["<pad>", "<eos>"] + vocab
        self.vocab = {t: i for i, t in enumerate(self.id_to_token)}
        self.pad_id = self.vocab["<pad>"]
        self.eos_id = self.vocab["<eos>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str) -> List[int]:
        return [self.vocab.get(ch, self.pad_id) for ch in text]

    def decode(self, ids: List[int]) -> str:
        out = []
        for idx in ids:
            if idx in (self.pad_id, self.eos_id):
                continue
            out.append(self.id_to_token[idx])
        return "".join(out)


def build_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = data.size(0) - seq_len - 1
    if max_start <= 0:
        raise ValueError("Sequence length is too long for dataset.")
    start_idx = torch.randint(0, max_start, (batch_size,), device=data.device)
    offsets = torch.arange(seq_len, device=data.device)
    idx = start_idx.unsqueeze(1) + offsets
    inputs = data[idx]
    labels = data[idx + 1]
    return inputs, labels


def split_data(data: torch.Tensor, eval_frac: float) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < eval_frac < 1.0:
        raise ValueError("eval_frac must be between 0 and 1.")
    cut = int(data.size(0) * (1.0 - eval_frac))
    return data[:cut], data[cut:]

def load_checkpoint(path: Path, device: torch.device) -> tuple[dict, dict, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state") or checkpoint.get("model_state_dict") or checkpoint
        config = checkpoint.get("config", {})
        tokenizer = checkpoint.get("tokenizer", {})
        return state, config, tokenizer
    return checkpoint, {}, {}

def sample_number(digits: int) -> int:
    if digits <= 1:
        return random.randint(0, 9)
    low = 10 ** (digits - 1)
    high = (10 ** digits) - 1
    return random.randint(low, high)


def build_math_corpus(
    lines: int,
    tasks: List[str],
    max_digits: int,
    mul_max_digits: int,
) -> str:
    templates = [
        "What is {a}+{b}={ans}\n",
        "Compute {a}+{b}={ans}\n",
        "Q: {a}+{b}={ans}\n",
        "What is {a}-{b}={ans}\n",
        "Compute {a}-{b}={ans}\n",
        "What is {a}*{b}={ans}\n",
        "Compute {a}*{b}={ans}\n",
    ]
    out = []
    for _ in range(lines):
        task = random.choice(tasks)
        digits = random.randint(1, max_digits)
        if task == "add":
            a = sample_number(digits)
            b = sample_number(digits)
            ans = a + b
            tmpl = random.choice(templates[:3])
            out.append(tmpl.format(a=a, b=b, ans=ans))
        elif task == "sub":
            a = sample_number(digits)
            b = sample_number(digits)
            if a < b:
                a, b = b, a
            ans = a - b
            tmpl = random.choice(templates[3:5])
            out.append(tmpl.format(a=a, b=b, ans=ans))
        else:
            a = sample_number(digits)
            b = sample_number(random.randint(1, mul_max_digits))
            ans = a * b
            tmpl = random.choice(templates[5:7])
            out.append(tmpl.format(a=a, b=b, ans=ans))
    return "".join(out)


def load_reasoning_text(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for item in data:
        instruction = item.get("instruction", "")
        response = item.get("response", "")
        if not instruction or not response:
            continue
        lines.append(f"User: {instruction}\nAssistant: {response}\n")
    return "\n".join(lines)


def load_openassistant_text(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for convo in data:
        for turn in convo:
            role = turn.get("role", "")
            content = turn.get("content", "")
            if not role or not content:
                continue
            if role == "prompter":
                lines.append(f"User: {content}")
            else:
                lines.append(f"Assistant: {content}")
        lines.append("")
    return "\n".join(lines)


def _sanitize_ascii(text: str) -> str:
    return "".join(ch for ch in text if ord(ch) < 128)


def build_curriculum_batch(
    tokenizer: CharTokenizer,
    batch_size: int,
    stage: str,
    max_len: int,
    ascii_only: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    input_ids = []
    labels = []

    for _ in range(batch_size):
        chosen = None
        for _attempt in range(10):
            prompt, _, full_text = generate_english_problem(stage)
            if ascii_only:
                prompt = _sanitize_ascii(prompt)
                full_text = _sanitize_ascii(full_text)
            full_tokens = tokenizer.encode(full_text)
            prompt_tokens = tokenizer.encode(prompt)
            if len(full_tokens) < 2:
                continue
            if len(full_tokens) > max_len:
                trim = len(full_tokens) - max_len
                full_tokens = full_tokens[trim:]
                if trim < len(prompt_tokens):
                    prompt_tokens = prompt_tokens[trim:]
                else:
                    prompt_tokens = []
            if len(prompt_tokens) >= max_len:
                prompt_tokens = prompt_tokens[: max_len - 1]
            chosen = (full_tokens, prompt_tokens)
            break

        if chosen is None:
            full_tokens = tokenizer.encode("Answer: ok " + END_TOKEN)
            prompt_tokens = tokenizer.encode("Answer:")
        else:
            full_tokens, prompt_tokens = chosen

        if len(full_tokens) < max_len:
            full_tokens = full_tokens + [tokenizer.pad_id] * (max_len - len(full_tokens))

        inp = full_tokens[:-1]
        lbl = full_tokens[1:]

        split_idx = min(len(prompt_tokens), max_len - 1)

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


def generate_sample(
    model: DendriticLLM,
    tokenizer: CharTokenizer,
    prompt: str,
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    top_p: float,
) -> str:
    tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            tokens,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_token_id=tokenizer.eos_id,
            pad_token_id=tokenizer.pad_id,
        )
    return tokenizer.decode(out[0].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/shakespeare.txt")
    parser.add_argument("--reasoning-path", default="data/reasoning_samples.json")
    parser.add_argument("--openassistant-path", default="data/openassistant_samples.json")
    parser.add_argument("--use-reasoning", action="store_true", default=True)
    parser.add_argument("--no-reasoning", dest="use_reasoning", action="store_false")
    parser.add_argument("--use-openassistant", action="store_true", default=True)
    parser.add_argument("--no-openassistant", dest="use_openassistant", action="store_false")
    parser.add_argument("--math-lines", type=int, default=20000)
    parser.add_argument("--math-tasks", default="add,sub,mul")
    parser.add_argument("--max-digits", type=int, default=6)
    parser.add_argument("--mul-max-digits", type=int, default=3)
    parser.add_argument("--ascii-only", action="store_true", default=True)
    parser.add_argument("--allow-nonascii", dest="ascii_only", action="store_false")
    parser.add_argument("--use-curriculum", action="store_true", default=True)
    parser.add_argument("--no-curriculum", dest="use_curriculum", action="store_false")
    parser.add_argument("--curriculum-stages", default="all")
    parser.add_argument("--curriculum-steps", type=int, default=200)
    parser.add_argument("--curriculum-max-len", type=int, default=192)
    parser.add_argument("--eval-frac", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--prompt", default="To be, or not to be, ")
    parser.add_argument("--max-new", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default="checkpoints/english_math_char.pt")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")

    base_text = data_path.read_text(encoding="utf-8")

    if args.use_reasoning:
        reasoning_path = Path(args.reasoning_path)
        if reasoning_path.exists():
            base_text += "\n\n" + load_reasoning_text(reasoning_path)

    if args.use_openassistant:
        openassistant_path = Path(args.openassistant_path)
        if openassistant_path.exists():
            base_text += "\n\n" + load_openassistant_text(openassistant_path)

    if args.ascii_only:
        base_text = _sanitize_ascii(base_text)

    tasks = [t.strip() for t in args.math_tasks.split(",") if t.strip()]
    math_text = build_math_corpus(
        args.math_lines,
        tasks,
        args.max_digits,
        args.mul_max_digits,
    )

    full_text = base_text + "\n\n" + math_text
    device = setup_device()

    model_config = {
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
        "use_carry_head": True,
        "carry_head_deterministic": True,
        "use_borrow_head": True,
        "borrow_head_deterministic": True,
        "use_mul_head": True,
        "reverse_add": False,
        "include_carry": False,
        "reverse_sub": False,
        "include_borrow": False,
        "reverse_mul": False,
        "digit_parse_mode": "last_run",
        "force_eos_after_math": False,
    }

    tokenizer = None
    resume_state = None

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        resume_state, ckpt_config, ckpt_tok = load_checkpoint(ckpt_path, device)
        model_config.update(ckpt_config)
        id_to_token = ckpt_tok.get("id_to_token")
        if id_to_token:
            tokenizer = CharTokenizer("", extra_chars="")
            tokenizer.id_to_token = id_to_token
            tokenizer.vocab = {t: i for i, t in enumerate(id_to_token)}
            tokenizer.pad_id = tokenizer.vocab.get("<pad>", 0)
            tokenizer.eos_id = tokenizer.vocab.get("<eos>", 1)
            allowed = set(tokenizer.vocab.keys())
            full_text = "".join(ch for ch in full_text if ch in allowed)

    if tokenizer is None:
        extra_chars = "".join(chr(i) for i in range(32, 127)) + END_TOKEN
        tokenizer = CharTokenizer(full_text, extra_chars=extra_chars)

    data_ids = torch.tensor(tokenizer.encode(full_text) + [tokenizer.eos_id], dtype=torch.long, device=device)
    train_ids, eval_ids = split_data(data_ids, args.eval_frac)

    digit_start = tokenizer.vocab.get("0")
    digit_end = tokenizer.vocab.get("9")
    if digit_start is None or digit_end is None or digit_end - digit_start != 9:
        raise ValueError("Digit tokens must be contiguous in vocab.")

    model_config.setdefault("vocab_size", tokenizer.vocab_size)
    model_config.setdefault("digit_token_start", digit_start)
    model_config.setdefault("digit_token_end", digit_end)
    model_config.setdefault("add_token_id", tokenizer.vocab.get("+", 0))
    model_config.setdefault("sub_token_id", tokenizer.vocab.get("-", 0))
    model_config.setdefault("mul_token_id", tokenizer.vocab.get("*", 0))
    model_config.setdefault("eq_token_id", tokenizer.vocab.get("=", 0))
    model_config.setdefault("comma_token_id", tokenizer.vocab.get(",", 0))
    model_config.setdefault("eos_token_id", tokenizer.eos_id)

    model = DendriticLLM(**model_config).to(device)
    if resume_state is not None:
        if isinstance(resume_state, dict) and "freqs_cis" in resume_state:
            resume_state = dict(resume_state)
            resume_state.pop("freqs_cis", None)
        model.load_state_dict(resume_state, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def eval_loss() -> float:
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for _ in range(args.eval_batches):
                inputs, labels = build_batch(eval_ids, args.batch_size, args.seq_len)
                if hasattr(model, "reset_state"):
                    model.reset_state()
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                )
                total += loss.item()
                count += 1
        model.train()
        return total / max(count, 1)

    start = time.time()
    model.train()

    if args.use_curriculum:
        if args.curriculum_stages == "all":
            curriculum_stages = ENGLISH_STAGES
        elif args.curriculum_stages == "highschool":
            curriculum_stages = HIGH_SCHOOL_STAGES
        else:
            curriculum_stages = [
                s.strip() for s in args.curriculum_stages.split(",") if s.strip()
            ]
        print(f"Curriculum stages: {', '.join(curriculum_stages)}")
        for stage in curriculum_stages:
            print(f"\n[Curriculum] Stage: {stage}")
            for step in range(1, args.curriculum_steps + 1):
                inputs, labels = build_curriculum_batch(
                    tokenizer,
                    args.batch_size,
                    stage,
                    args.curriculum_max_len,
                    args.ascii_only,
                )
                inputs = inputs.to(device)
                labels = labels.to(device)

                if hasattr(model, "reset_state"):
                    model.reset_state()
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                if step % max(1, args.curriculum_steps // 4) == 0 or step == 1:
                    print(f"  step {step:04d}/{args.curriculum_steps} loss={loss.item():.4f}")
    for step in range(1, args.steps + 1):
        inputs, labels = build_batch(train_ids, args.batch_size, args.seq_len)
        if hasattr(model, "reset_state"):
            model.reset_state()
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.eval_every == 0 or step == 1:
            avg_loss = eval_loss()
            perplexity = float(torch.exp(torch.tensor(avg_loss)))
            sample = generate_sample(
                model,
                tokenizer,
                args.prompt,
                device,
                max_new=args.max_new,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
            math_prompt = "What is 123+456="
            prev_force = model.force_eos_after_math
            model.force_eos_after_math = True
            math_sample = generate_sample(
                model,
                tokenizer,
                math_prompt,
                device,
                max_new=12,
                temperature=0.7,
                top_k=10,
                top_p=1.0,
            )
            model.force_eos_after_math = prev_force
            print(f"step {step:04d} loss={loss.item():.4f} eval={avg_loss:.4f} ppl={perplexity:.2f}")
            print(sample)
            print(f"[math] {math_sample}")

    elapsed = time.time() - start
    ckpt = {
        "model_state": model.state_dict(),
        "config": model_config,
        "tokenizer": {
            "id_to_token": tokenizer.id_to_token,
        },
        "metrics": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "elapsed_sec": elapsed,
        },
    }
    torch.save(ckpt, args.output)
    print(f"Saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
