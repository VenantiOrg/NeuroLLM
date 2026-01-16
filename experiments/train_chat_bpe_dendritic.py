#!/usr/bin/env python3
"""
Chat fine-tune DendriticLLM with assistant-only loss using GPT-2 BPE.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
    return _DIGIT_SPLIT_RE.sub(" ", text)


class BPETokenizer:
    def __init__(self, name: str = "gpt2", digit_split: bool = True):
        if not HAS_TIKTOKEN:
            raise RuntimeError("tiktoken required: pip install tiktoken")
        self.enc = tiktoken.get_encoding(name)
        self.name = name
        self.pad_id = self.enc.eot_token
        self.eos_id = self.enc.eot_token
        self.digit_split = digit_split

    def _preprocess(self, text: str) -> str:
        if not self.digit_split:
            return text
        return split_digits(text)

    def encode(self, text: str) -> List[int]:
        text = self._preprocess(text)
        return self.enc.encode(text, allowed_special=set())

    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return self.enc.decode(tokens)


CHAT_STAGES = [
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


def load_openassistant_conversations(path: Path) -> List[List[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    conversations = []
    for convo in data:
        lines = []
        for turn in convo:
            role = turn.get("role", "")
            content = turn.get("content", "")
            if not role or not content:
                continue
            if role == "prompter":
                lines.append(f"User: {content}")
            else:
                lines.append(f"Assistant: {content}")
        if lines:
            conversations.append(lines)
    return conversations


def load_reasoning_pairs(path: Path, max_samples: int) -> List[List[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if max_samples:
        data = data[:max_samples]
    conversations = []
    for item in data:
        instruction = item.get("instruction", "")
        response = item.get("response", "")
        if not instruction or not response:
            continue
        conversations.append([
            f"User: {instruction}",
            f"Assistant: {response}",
        ])
    return conversations


def build_math_chats(samples: int, max_digits: int) -> List[List[str]]:
    def sample_number(digits: int) -> int:
        if digits <= 1:
            return random.randint(0, 9)
        low = 10 ** (digits - 1)
        high = (10 ** digits) - 1
        return random.randint(low, high)

    conversations = []
    for _ in range(samples):
        digits = random.randint(1, max_digits)
        a = sample_number(digits)
        b = sample_number(digits)
        prompt = f"User: What is {a} + {b} ="
        answer = f"Assistant: {a + b}"
        conversations.append([prompt, answer])
    return conversations


def build_curriculum_chats(samples: int, stages: List[str]) -> List[List[str]]:
    conversations = []
    for _ in range(samples):
        stage = random.choice(stages)
        prompt, answer, _full = generate_english_problem(stage)
        if "User:" in prompt and "Assistant:" in prompt:
            lines = [line.strip() for line in prompt.splitlines() if line.strip()]
            user_line = next((line for line in lines if line.startswith("User:")), None)
            if user_line is None:
                user_line = prompt.strip()
            conversations.append([user_line, f"Assistant: {answer}"])
        else:
            conversations.append([f"User: {prompt}", f"Assistant: {answer}"])
    return conversations


def encode_with_mask(
    tokenizer: BPETokenizer,
    lines: List[str],
    max_len: int,
) -> Tuple[List[int], List[int]]:
    tokens: List[int] = []
    targets: List[int] = []

    for i, line in enumerate(lines):
        segment = line
        if i < len(lines) - 1:
            segment += "\n"
        segment_tokens = tokenizer.encode(segment)
        if line.startswith("Assistant:"):
            prefix = "Assistant: "
            if line.startswith(prefix):
                prefix_len = len(tokenizer.encode(prefix))
            else:
                prefix_len = len(tokenizer.encode("Assistant:"))
            for j, tok in enumerate(segment_tokens):
                if j >= prefix_len:
                    targets.append(tok)
                else:
                    targets.append(-100)
        else:
            targets.extend([-100] * len(segment_tokens))

        tokens.extend(segment_tokens)

        if len(tokens) >= max_len:
            tokens = tokens[:max_len]
            targets = targets[:max_len]
            break

    if len(tokens) < max_len:
        pad_len = max_len - len(tokens)
        tokens += [tokenizer.pad_id] * pad_len
        targets += [-100] * pad_len

    if len(tokens) < 2:
        tokens = tokens + [tokenizer.pad_id]
        targets = targets + [-100]

    inp = tokens[:-1]
    lbl = targets[1:]
    return inp, lbl


def encode_dataset(
    tokenizer: BPETokenizer,
    conversations: List[List[str]],
    max_len: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    inputs = []
    labels = []
    for lines in conversations:
        inp, lbl = encode_with_mask(tokenizer, lines, max_len)
        inputs.append(inp)
        labels.append(lbl)
    return inputs, labels


def build_batch(
    encoded_inputs: List[List[int]],
    encoded_labels: List[List[int]],
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inputs = []
    labels = []
    total = len(encoded_inputs)
    for _ in range(batch_size):
        idx = random.randrange(total)
        inputs.append(encoded_inputs[idx])
        labels.append(encoded_labels[idx])
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def split_examples(examples: List[List[str]], eval_frac: float) -> Tuple[List[List[str]], List[List[str]]]:
    random.shuffle(examples)
    cut = int(len(examples) * (1.0 - eval_frac))
    return examples[:cut], examples[cut:]


def load_checkpoint(path: Path, device: torch.device) -> Tuple[dict, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state") or checkpoint.get("model_state_dict") or checkpoint
        config = checkpoint.get("config", {})
        return state, config
    return checkpoint, {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/english_math_bpe.pt")
    parser.add_argument("--output", default="checkpoints/english_math_bpe_chat.pt")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--eval-frac", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--openassistant-path", default="data/openassistant_samples.json")
    parser.add_argument("--reasoning-path", default="data/reasoning_samples.json")
    parser.add_argument("--reasoning-max", type=int, default=4000)
    parser.add_argument("--use-openassistant", action="store_true", default=True)
    parser.add_argument("--no-openassistant", dest="use_openassistant", action="store_false")
    parser.add_argument("--use-reasoning", action="store_true", default=False)
    parser.add_argument("--no-reasoning", dest="use_reasoning", action="store_false")
    parser.add_argument("--use-curriculum", action="store_true", default=True)
    parser.add_argument("--no-curriculum", dest="use_curriculum", action="store_false")
    parser.add_argument("--curriculum-samples", type=int, default=15000)
    parser.add_argument(
        "--curriculum-stages",
        default="chat",
        help="Stage list: chat (default), all, highschool, or comma-separated names.",
    )
    parser.add_argument("--add-math-chats", type=int, default=500)
    parser.add_argument("--max-math-digits", type=int, default=6)
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--digit-split", action="store_true", default=True)
    parser.add_argument("--no-digit-split", dest="digit_split", action="store_false")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = setup_device()
    tokenizer = BPETokenizer(name=args.tokenizer_name, digit_split=args.digit_split)

    conversations: List[List[str]] = []

    if args.use_openassistant:
        oa_path = Path(args.openassistant_path)
        if oa_path.exists():
            conversations.extend(load_openassistant_conversations(oa_path))

    if args.use_reasoning:
        reasoning_path = Path(args.reasoning_path)
        if reasoning_path.exists():
            conversations.extend(load_reasoning_pairs(reasoning_path, args.reasoning_max))

    if args.use_curriculum:
        if args.curriculum_stages == "chat":
            stages = CHAT_STAGES
        elif args.curriculum_stages == "highschool":
            stages = HIGH_SCHOOL_STAGES
        elif args.curriculum_stages == "all":
            stages = ENGLISH_STAGES
        else:
            stages = [s.strip() for s in args.curriculum_stages.split(",") if s.strip()]
        conversations.extend(build_curriculum_chats(args.curriculum_samples, stages))

    if args.add_math_chats > 0:
        conversations.extend(build_math_chats(args.add_math_chats, args.max_math_digits))

    if not conversations:
        raise ValueError("No conversations found. Enable data sources or add math chats.")

    train_convos, eval_convos = split_examples(conversations, args.eval_frac)
    train_inputs, train_labels = encode_dataset(tokenizer, train_convos, args.max_len)
    eval_inputs, eval_labels = encode_dataset(tokenizer, eval_convos, args.max_len)
    print(f"Prepared {len(train_inputs)} train and {len(eval_inputs)} eval examples.")

    resume_state = None
    model_config = {
        "vocab_size": tokenizer.enc.n_vocab,
        "max_seq_len": args.max_len,
        "eos_token_id": tokenizer.eos_id,
    }

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        resume_state, ckpt_config = load_checkpoint(ckpt_path, device)
        model_config.update(ckpt_config)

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
                inputs, labels = build_batch(eval_inputs, eval_labels, args.batch_size)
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
                total += loss.item()
                count += 1
        model.train()
        return total / max(1, count)

    start = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        inputs, labels = build_batch(train_inputs, train_labels, args.batch_size)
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
