#!/usr/bin/env python3
"""
Download the LIMA dataset and convert it to cl100k chat token sequences.
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.data.tokenizer import ConversationTokenizer


def normalize_role(role: Optional[str]) -> str:
    if not role:
        return "user"
    role = role.lower()
    if role in {"assistant", "gpt", "bot", "model"}:
        return "assistant"
    if role in {"system", "system_prompt"}:
        return "system"
    return "user"


def extract_messages(sample: Dict) -> Optional[List[Dict[str, str]]]:
    if "conversations" in sample and sample["conversations"]:
        conv = sample["conversations"]
        if isinstance(conv[0], dict):
            messages = []
            for msg in conv:
                role = normalize_role(msg.get("from") or msg.get("role") or msg.get("speaker"))
                content = msg.get("value") or msg.get("content") or msg.get("text") or ""
                content = content.strip()
                if content:
                    messages.append({"role": role, "content": content})
            return messages if len(messages) >= 2 else None
        if isinstance(conv[0], str):
            messages = []
            for idx, text in enumerate(conv):
                content = text.strip()
                if not content:
                    continue
                role = "user" if idx % 2 == 0 else "assistant"
                messages.append({"role": role, "content": content})
            return messages if len(messages) >= 2 else None

    if "messages" in sample and sample["messages"]:
        messages = []
        for msg in sample["messages"]:
            if not isinstance(msg, dict):
                continue
            role = normalize_role(msg.get("from") or msg.get("role"))
            content = msg.get("value") or msg.get("content") or msg.get("text") or ""
            content = content.strip()
            if content:
                messages.append({"role": role, "content": content})
        return messages if len(messages) >= 2 else None

    for prompt_key, reply_key in [
        ("instruction", "output"),
        ("prompt", "response"),
        ("input", "output"),
        ("question", "answer"),
    ]:
        if prompt_key in sample and reply_key in sample:
            prompt = str(sample[prompt_key]).strip()
            reply = str(sample[reply_key]).strip()
            if prompt and reply:
                return [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": reply},
                ]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="GAIR/lima")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default="data/lima_train.pt")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tokenizer = ConversationTokenizer()

    ds = load_dataset(args.dataset, split=args.split)
    indices = list(range(len(ds)))
    if args.shuffle:
        rng.shuffle(indices)
    if args.max_samples and args.max_samples < len(indices):
        indices = indices[:args.max_samples]

    conversations: List[List[int]] = []
    for idx in indices:
        sample = ds[int(idx)]
        messages = extract_messages(sample)
        if not messages:
            continue
        conversations.append(tokenizer.encode_conversation(messages))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"conversations": conversations}, output_path)
    print(f"Saved {len(conversations)} conversations to {output_path}")


if __name__ == "__main__":
    main()
