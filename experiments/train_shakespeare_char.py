#!/usr/bin/env python3
"""
Quick char-level training on Shakespeare for novel sentence generation.
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.train_algorithmic import setup_device
from neurallm.models.dendritic_llm import DendriticLLM


class CharTokenizer:
    def __init__(self, text: str):
        vocab = sorted(set(text))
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


def build_batch(data: torch.Tensor, batch_size: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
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


def load_checkpoint(path: Path, device: torch.device) -> tuple[dict, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state") or checkpoint.get("model_state_dict") or checkpoint
        config = checkpoint.get("config", {})
        return state, config
    return checkpoint, {}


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
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-frac", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--prompt", default="To be, or not to be, ")
    parser.add_argument("--max-new", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="checkpoints/english_shakespeare.pt")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")

    text = data_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    device = setup_device()

    data_ids = torch.tensor(tokenizer.encode(text) + [tokenizer.eos_id], dtype=torch.long, device=device)
    train_ids, eval_ids = split_data(data_ids, args.eval_frac)

    model_config = {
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
        "eos_token_id": tokenizer.eos_id,
    }

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if ckpt_path.exists():
            state, ckpt_config = load_checkpoint(ckpt_path, device)
            if ckpt_config:
                model_config.update(ckpt_config)
            model = DendriticLLM(**model_config).to(device)
            if isinstance(state, dict) and "freqs_cis" in state:
                state = dict(state)
                state.pop("freqs_cis", None)
            model.load_state_dict(state, strict=False)
        else:
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    else:
        model = DendriticLLM(**model_config).to(device)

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

    if args.eval_only:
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
        print(f"eval_loss={avg_loss:.4f} perplexity={perplexity:.2f}")
        print(sample)
        return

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
            print(f"step {step:04d} loss={loss.item():.4f} eval={avg_loss:.4f} ppl={perplexity:.2f}")
            print(sample)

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
