#!/usr/bin/env python3
"""
Evaluate BPE-trained NeuroLLM on TinyStories (in-domain).
"""

import os
import sys
import math
import torch
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

try:
    import tiktoken
except ImportError:
    print("Run: pip install tiktoken")
    sys.exit(1)

DATA_DIR = Path(__file__).parent / "data"


def setup_device():
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BPETokenizer:
    def __init__(self):
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab
    
    def encode(self, text: str, max_len: int = 512):
        return self.enc.encode(text, allowed_special=set())[:max_len]
    
    def decode(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return self.enc.decode(tokens)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="neuro_bpe.pt")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seq_len", type=int, default=256)
    args = parser.parse_args()
    
    device = setup_device()
    print(f"Device: {device}")
    
    tokenizer = BPETokenizer()
    print(f"Vocab: {tokenizer.vocab_size:,}")
    
    # Load model
    if Path(args.checkpoint).exists():
        print(f"Loading: {args.checkpoint}")
        model = NeuroLLM.load(args.checkpoint, device)
    else:
        print(f"Checkpoint not found: {args.checkpoint}")
        return
    
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    
    # Load TinyStories test data (use last 10% of data)
    path = DATA_DIR / "tinystories.txt"
    if not path.exists():
        print(f"Error: {path} not found")
        return
    
    print(f"\nLoading TinyStories from {path}...")
    with open(path, 'r', errors='ignore') as f:
        content = f.read()
    
    stories = [s.strip() for s in content.split('---STORY---') if s.strip()]
    
    # Use last 10% as test set
    test_start = int(len(stories) * 0.9)
    test_stories = stories[test_start:test_start + args.samples]
    print(f"Evaluating on {len(test_stories)} test stories")
    
    # Evaluate perplexity
    print("\n" + "="*50)
    print("  TINYSTORIES PERPLEXITY")
    print("="*50)
    
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for i, story in enumerate(test_stories):
            tokens = tokenizer.encode(story, args.seq_len + 1)
            if len(tokens) < 10:
                continue
            
            input_ids = torch.tensor([tokens[:-1]], dtype=torch.long, device=device)
            targets = torch.tensor([tokens[1:]], dtype=torch.long, device=device)
            
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.view(-1, model.vocab_size),
                targets.view(-1),
                reduction='sum'
            )
            
            total_loss += loss.item()
            total_tokens += targets.numel()
            
            if (i + 1) % 20 == 0:
                ppl = math.exp(total_loss / total_tokens)
                print(f"  {i+1}/{len(test_stories)} | Perplexity: {ppl:.2f}")
    
    perplexity = math.exp(total_loss / total_tokens)
    avg_loss = total_loss / total_tokens
    
    print(f"\n{'='*50}")
    print(f"  RESULTS")
    print(f"{'='*50}")
    print(f"  Average Loss: {avg_loss:.4f}")
    print(f"  Perplexity:   {perplexity:.2f}")
    print(f"{'='*50}")
    
    # Generate samples
    print(f"\n{'='*50}")
    print("  SAMPLE GENERATIONS")
    print(f"{'='*50}")
    
    prompts = [
        "Once upon a time",
        "The little girl",
        "One day, a boy named",
    ]
    
    for prompt in prompts:
        tokens = tokenizer.encode(prompt)
        input_ids = torch.tensor([tokens], device=device)
        
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=50, temperature=0.8, top_p=0.9)
        
        generated = tokenizer.decode(output[0])
        print(f"\nPrompt: {prompt}")
        print(f"Output: {generated}")


if __name__ == "__main__":
    main()
