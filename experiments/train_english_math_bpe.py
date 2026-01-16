#!/usr/bin/env python3
"""
Train DendriticLLM with a GPT-2 BPE tokenizer on English + math data.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import setup_device
from experiments.train_english import ENGLISH_STAGES, HIGH_SCHOOL_STAGES, generate_english_problem
from neurallm.models.dendritic_llm import DendriticLLM

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


_DIGIT_SPLIT_RE = re.compile(r"(?<=\d)(?=\d)")


def split_digits(text: str) -> str:
    """Insert spaces between consecutive digits."""
    return _DIGIT_SPLIT_RE.sub(" ", text)


class BPETokenizer:
    def __init__(self, name: str = "gpt2", digit_split: bool = True):
        if not HAS_TIKTOKEN:
            raise RuntimeError("tiktoken required: pip install tiktoken")
        self.enc = tiktoken.get_encoding(name)
        self.name = name
        self.vocab_size = self.enc.n_vocab
        self.pad_id = self.enc.eot_token
        self.eos_id = self.enc.eot_token
        self.digit_split = digit_split

    def _preprocess(self, text: str) -> str:
        if not self.digit_split:
            return text
        return split_digits(text)

    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        text = self._preprocess(text)
        tokens = self.enc.encode(text, allowed_special=set())
        if max_len is not None:
            tokens = tokens[:max_len]
        return tokens

    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return self.enc.decode(tokens)

    def pad(self, tokens: List[int], length: int) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [self.pad_id] * (length - len(tokens))


def build_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = data.size(0) - seq_len - 1
    if max_start <= 0:
        raise ValueError("Sequence length is too long for dataset.")
    start_idx = torch.randint(0, max_start, (batch_size,), device=data.device)
    offsets = torch.arange(seq_len, device=data.device)
    idx = start_idx.unsqueeze(1) + offsets
    inputs = data[idx]
    labels = data[idx + 1]
    return inputs, labels


def split_data(data: torch.Tensor, eval_frac: float) -> Tuple[torch.Tensor, torch.Tensor]:
    cut = int(data.size(0) * (1.0 - eval_frac))
    return data[:cut], data[cut:]


def load_checkpoint(path: Path, device: torch.device) -> Tuple[dict, dict, dict]:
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
        "What is {a} + {b} = {ans}\n",
        "Compute {a} + {b} = {ans}\n",
        "Q: {a} + {b} = {ans}\n",
        "What is {a} - {b} = {ans}\n",
        "Compute {a} - {b} = {ans}\n",
        "What is {a} * {b} = {ans}\n",
        "Compute {a} * {b} = {ans}\n",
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


def build_curriculum_corpus(lines: int, stages: List[str]) -> str:
    out = []
    for _ in range(lines):
        stage = random.choice(stages)
        _prompt, _answer, full_text = generate_english_problem(stage)
        out.append(full_text + "\n")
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


def _single_token(enc, candidates: List[str]) -> Optional[int]:
    for text in candidates:
        ids = enc.encode(text, allowed_special=set())
        if len(ids) == 1:
            return ids[0]
    return None


def resolve_digit_tokens(tokenizer: BPETokenizer) -> Tuple[Optional[List[int]], Optional[Dict[int, int]]]:
    digit_token_ids = []
    digit_token_map: Dict[int, int] = {}

    for digit in range(10):
        preferred = f" {digit}"
        token_id = _single_token(tokenizer.enc, [preferred, str(digit)])
        if token_id is None:
            digit_token_ids = None
            break
        digit_token_ids.append(token_id)

    for digit in range(10):
        for variant in (str(digit), f" {digit}"):
            token_id = _single_token(tokenizer.enc, [variant])
            if token_id is not None:
                digit_token_map[token_id] = digit

    if digit_token_ids is None or len(digit_token_ids) != 10:
        digit_token_ids = None
    if not digit_token_map:
        digit_token_map = None
    return digit_token_ids, digit_token_map


def build_operator_tokens(tokenizer: BPETokenizer) -> Dict[str, Optional[int]]:
    return {
        "add": _single_token(tokenizer.enc, [" +", "+"]),
        "sub": _single_token(tokenizer.enc, [" -", "-"]),
        "mul": _single_token(tokenizer.enc, [" *", "*"]),
        "eq": _single_token(tokenizer.enc, [" =", "="]),
        "comma": _single_token(tokenizer.enc, [",", " ,"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--eval-frac", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--math-lines", type=int, default=4000)
    parser.add_argument("--math-tasks", default="add,sub,mul")
    parser.add_argument("--max-digits", type=int, default=6)
    parser.add_argument("--mul-max-digits", type=int, default=3)
    parser.add_argument("--curriculum-lines", type=int, default=12000)
    parser.add_argument(
        "--curriculum-stages",
        default="chat",
        help="Stage list: chat, all, highschool, or comma-separated names.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output", default="checkpoints/english_math_bpe.pt")
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--digit-split", action="store_true", default=True)
    parser.add_argument("--no-digit-split", dest="digit_split", action="store_false")
    parser.add_argument("--use-openassistant", action="store_true")
    parser.add_argument("--openassistant-path", default="data/openassistant_samples.json")
    parser.add_argument("--use-reasoning", action="store_true")
    parser.add_argument("--reasoning-path", default="data/reasoning_samples.json")
    parser.add_argument("--use-shakespeare", action="store_true")
    parser.add_argument("--shakespeare-path", default="data/shakespeare.txt")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = setup_device()

    base_text = ""
    if args.use_shakespeare:
        shakespeare_path = Path(args.shakespeare_path)
        if shakespeare_path.exists():
            base_text += shakespeare_path.read_text(encoding="utf-8")

    if args.use_reasoning:
        reasoning_path = Path(args.reasoning_path)
        if reasoning_path.exists():
            base_text += "\n\n" + load_reasoning_text(reasoning_path)

    if args.use_openassistant:
        openassistant_path = Path(args.openassistant_path)
        if openassistant_path.exists():
            base_text += "\n\n" + load_openassistant_text(openassistant_path)

    tasks = [t.strip() for t in args.math_tasks.split(",") if t.strip()]
    math_text = build_math_corpus(
        args.math_lines,
        tasks,
        args.max_digits,
        args.mul_max_digits,
    )

    curriculum_text = ""
    if args.curriculum_lines > 0:
        if args.curriculum_stages == "chat":
            stages = [
                "paragraph_completion",
                "story_continuation",
                "story_generation",
                "reading_inference",
                "conversation_greeting",
                "conversation_polite",
                "conversation_smalltalk",
                "conversation_followup",
                "conversation_clarify",
                "conversation_correction",
                "conversation_refusal",
                "conversation_privacy",
                "conversation_injection",
                "conversation_typos",
                "conversation_slang",
                "conversation_emojis",
                "conversation_allcaps",
                "conversation_topic_shift",
                "conversation_repeat",
                "conversation_empty",
                "conversation_multi_turn",
            ]
        elif args.curriculum_stages == "highschool":
            stages = HIGH_SCHOOL_STAGES
        elif args.curriculum_stages == "all":
            stages = ENGLISH_STAGES
        else:
            stages = [s.strip() for s in args.curriculum_stages.split(",") if s.strip()]
        curriculum_text = build_curriculum_corpus(args.curriculum_lines, stages)

    full_text = (base_text + "\n\n" + curriculum_text + "\n\n" + math_text).strip()
    if not full_text:
        raise ValueError("No training text found. Enable at least one data source.")

    tokenizer = BPETokenizer(name=args.tokenizer_name, digit_split=args.digit_split)
    data_ids = tokenizer.encode(full_text) + [tokenizer.eos_id]
    data_ids = torch.tensor(data_ids, dtype=torch.long, device=device)
    train_ids, eval_ids = split_data(data_ids, args.eval_frac)

    resume_state = None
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

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        resume_state, ckpt_config, _ckpt_tok = load_checkpoint(ckpt_path, device)
        model_config.update(ckpt_config)

    digit_token_ids, digit_token_map = resolve_digit_tokens(tokenizer)
    operator_tokens = build_operator_tokens(tokenizer)
    add_id = operator_tokens["add"]
    sub_id = operator_tokens["sub"]
    mul_id = operator_tokens["mul"]
    eq_id = operator_tokens["eq"]
    comma_id = operator_tokens["comma"]

    if digit_token_ids is None or digit_token_map is None:
        print("WARNING: Could not resolve digit tokens for BPE. Math heads may be unreliable.")
    if add_id is None or sub_id is None or mul_id is None or eq_id is None:
        print("WARNING: Missing operator token IDs for BPE. Disabling math heads.")
        model_config["use_carry_head"] = False
        model_config["use_borrow_head"] = False
        model_config["use_mul_head"] = False

    model_config.setdefault("vocab_size", tokenizer.vocab_size)
    if digit_token_ids is not None:
        model_config["digit_token_ids"] = digit_token_ids
    if digit_token_map is not None:
        model_config["digit_token_map"] = digit_token_map
    if add_id is not None:
        model_config["add_token_id"] = add_id
    if sub_id is not None:
        model_config["sub_token_id"] = sub_id
    if mul_id is not None:
        model_config["mul_token_id"] = mul_id
    if eq_id is not None:
        model_config["eq_token_id"] = eq_id
    if comma_id is not None:
        model_config["comma_token_id"] = comma_id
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
        optimizer.step()

        if step == 1 or step % args.eval_every == 0:
            elapsed = time.time() - start
            eval_val = eval_loss()
            print(
                f"step {step:04d} loss={loss.item():.4f} "
                f"eval={eval_val:.4f} time={elapsed:.1f}s"
            )

    checkpoint = {
        "model_state": model.state_dict(),
        "config": model_config,
        "tokenizer": {
            "type": "bpe",
            "name": tokenizer.name,
            "digit_split": tokenizer.digit_split,
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    print(f"Saved checkpoint to {out_path}")


if __name__ == "__main__":
    main()
