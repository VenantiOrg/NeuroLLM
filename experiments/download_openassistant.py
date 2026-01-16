#!/usr/bin/env python3
"""
Download and prepare OpenAssistant conversations for NeuroLLM training.

Outputs JSONL lines with a single "text" field:
User: ...
Assistant: ... |
User: ...
Assistant: ... |

Run:
  python3.11 experiments/download_openassistant.py --max_samples 100000
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def try_load_datasets():
    try:
        from datasets import load_dataset
        return load_dataset
    except ImportError:
        print("Missing 'datasets'. Install with: pip install datasets")
        return None


def build_index(dataset) -> Tuple[Dict[str, Dict], Dict[str, List[str]]]:
    messages = {}
    children = {}
    for row in dataset:
        msg_id = row.get("message_id") or row.get("id")
        if not msg_id:
            continue
        messages[msg_id] = row
        parent = row.get("parent_id")
        if parent:
            children.setdefault(parent, []).append(msg_id)
    return messages, children


def is_assistant(role: str) -> bool:
    return role in {"assistant", "assistant_response", "assistant_message"}


def is_user(role: str) -> bool:
    return role in {"user", "prompter", "human"}


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def conversation_from_leaf(
    leaf_id: str,
    messages: Dict[str, Dict],
    end_token: str,
    lang: Optional[str],
    min_quality: Optional[float],
) -> Optional[Tuple[str, int]]:
    chain = []
    seen = set()
    curr = leaf_id
    while curr and curr in messages:
        if curr in seen:
            return None
        seen.add(curr)
        msg = messages[curr]
        chain.append(msg)
        curr = msg.get("parent_id")
    chain.reverse()

    lines = []
    turns = 0
    for msg in chain:
        role = msg.get("role", "")
        text = normalize_text(msg.get("text", ""))
        if not text:
            continue
        msg_lang = msg.get("lang") or msg.get("language")
        if lang and msg_lang and msg_lang != lang:
            return None
        quality = msg.get("quality")
        if min_quality is not None and quality is not None and quality < min_quality:
            return None
        if is_user(role):
            lines.append(f"User: {text}")
        elif is_assistant(role):
            lines.append(f"Assistant: {text} {end_token}")
            turns += 1
        else:
            return None

    if not lines or not lines[-1].startswith("Assistant:"):
        return None

    return "\n".join(lines), turns


def main():
    parser = argparse.ArgumentParser(description="Prepare OpenAssistant conversations (JSONL)")
    parser.add_argument("--dataset", default="OpenAssistant/oasst1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default="experiments/data/openassistant_conversations.jsonl")
    parser.add_argument("--output_txt", default=None)
    parser.add_argument("--max_samples", type=int, default=100000)
    parser.add_argument("--min_turns", type=int, default=2)
    parser.add_argument("--max_turns", type=int, default=8)
    parser.add_argument("--min_chars", type=int, default=40)
    parser.add_argument("--max_chars", type=int, default=4000)
    parser.add_argument("--lang", default="en")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--best_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rank_max", type=int, default=0)
    parser.add_argument("--min_quality", type=float, default=None)
    parser.add_argument("--end_token", default="|")
    args = parser.parse_args()

    load_dataset = try_load_datasets()
    if load_dataset is None:
        return

    dataset = load_dataset(args.dataset, split=args.split)
    print(f"Loaded {len(dataset)} rows from {args.dataset}:{args.split}")

    messages, children = build_index(dataset)

    assistant_ids = []
    for msg_id, msg in messages.items():
        role = msg.get("role", "")
        if not is_assistant(role):
            continue
        if args.best_only and "rank" in msg and msg["rank"] is not None:
            if msg["rank"] > args.rank_max:
                continue
        if len(children.get(msg_id, [])) == 0:
            assistant_ids.append(msg_id)

    random.Random(args.seed).shuffle(assistant_ids)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_txt_path = Path(args.output_txt) if args.output_txt else None

    seen = set()
    kept = 0
    with open(output_path, "w") as f_json:
        f_txt = open(out_txt_path, "w") if out_txt_path else None
        try:
            for msg_id in assistant_ids:
                result = conversation_from_leaf(
                    msg_id,
                    messages,
                    end_token=args.end_token,
                    lang=args.lang,
                    min_quality=args.min_quality,
                )
                if result is None:
                    continue
                text, turns = result
                if turns < args.min_turns or turns > args.max_turns:
                    continue
                if len(text) < args.min_chars or len(text) > args.max_chars:
                    continue
                if text in seen:
                    continue
                seen.add(text)
                record = {
                    "text": text,
                    "turns": turns,
                    "source": args.dataset,
                }
                f_json.write(json.dumps(record) + "\n")
                if f_txt:
                    f_txt.write(text + "\n")
                kept += 1
                if kept >= args.max_samples:
                    break
        finally:
            if f_txt:
                f_txt.close()

    print(f"Saved {kept} conversations to {output_path}")
    if out_txt_path:
        print(f"Saved text to {out_txt_path}")


if __name__ == "__main__":
    main()
