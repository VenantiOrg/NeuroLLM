#!/usr/bin/env python3
"""
Evaluate NeuroLLM perplexity on WikiText-2.

This tests generalization - model was trained on TinyStories,
WikiText-2 was NOT seen during training.

Lower perplexity = better generalization.
"""

import os
import sys
import math
import torch
import torch.nn.functional as F
from pathlib import Path
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM


def setup_device():
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class CharTokenizer:
    def __init__(self):
        self.vocab_size = 512
        self.pad_id = 0
    
    def encode(self, text: str, max_len: int = 512):
        tokens = [min(ord(c), 510) + 1 for c in text[:max_len]]
        return tokens
    
    def decode(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return ''.join(chr(max(0, t - 1)) for t in tokens if t > 0)


def evaluate_perplexity(
    model: NeuroLLM,
    tokenizer: CharTokenizer,
    device: torch.device,
    max_samples: int = 100,
    seq_len: int = 256,
):
    """
    Evaluate perplexity on WikiText-2 test set.
    
    Perplexity = exp(average cross-entropy loss)
    Lower is better. Random would be ~512 (vocab size).
    """
    print("Loading WikiText-2 test set...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    
    # Filter empty and short texts
    texts = [item['text'] for item in dataset if len(item['text'].strip()) > 50]
    texts = texts[:max_samples]
    
    print(f"Evaluating on {len(texts)} samples (seq_len={seq_len})...")
    
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for i, text in enumerate(texts):
            # Tokenize
            tokens = tokenizer.encode(text, seq_len + 1)
            if len(tokens) < 10:
                continue
            
            # Create input and target
            input_ids = torch.tensor([tokens[:-1]], dtype=torch.long, device=device)
            targets = torch.tensor([tokens[1:]], dtype=torch.long, device=device)
            
            # Forward pass
            logits = model(input_ids)
            
            # Calculate cross-entropy loss
            loss = F.cross_entropy(
                logits.view(-1, model.vocab_size),
                targets.view(-1),
                reduction='sum'
            )
            
            total_loss += loss.item()
            total_tokens += targets.numel()
            
            if (i + 1) % 20 == 0:
                current_ppl = math.exp(total_loss / total_tokens)
                print(f"  {i+1}/{len(texts)} | Perplexity: {current_ppl:.2f}")
    
    # Final perplexity
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return perplexity, avg_loss


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate perplexity on WikiText-2")
    parser.add_argument("--checkpoint", default="neuro_finetuned.pt")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--seq_len", type=int, default=256)
    args = parser.parse_args()
    
    device = setup_device()
    print(f"Device: {device}")
    
    tokenizer = CharTokenizer()
    
    # Load model
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        print(f"Loading: {args.checkpoint}")
        model = NeuroLLM.load(args.checkpoint, device)
    else:
        print(f"Creating new model (no checkpoint found)")
        model = NeuroLLM.create(vocab_size=tokenizer.vocab_size, size="tiny")
    
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    
    # Evaluate
    perplexity, avg_loss = evaluate_perplexity(
        model, tokenizer, device,
        max_samples=args.max_samples,
        seq_len=args.seq_len,
    )
    
    print(f"\n{'='*50}")
    print(f"  WIKITEXT-2 PERPLEXITY RESULTS")
    print(f"{'='*50}")
    print(f"  Average Loss: {avg_loss:.4f}")
    print(f"  Perplexity:   {perplexity:.2f}")
    print(f"{'='*50}")
    
    # Interpretation
    print(f"\nInterpretation:")
    if perplexity < 100:
        print(f"  ✓ Good generalization")
    elif perplexity < 200:
        print(f"  ~ Moderate generalization")
    elif perplexity < 512:
        print(f"  ! Limited generalization (but better than random)")
    else:
        print(f"  ✗ No generalization (random baseline is ~512)")
    
    print(f"\nBaselines (char-level):")
    print(f"  Random: ~512 (vocab size)")
    print(f"  Good char-LM: 2-10")
    print(f"  Trained on TinyStories only, so higher expected")


if __name__ == "__main__":
    main()
