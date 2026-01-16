#!/usr/bin/env python3
"""
Evaluate BPE-trained NeuroLLM on WikiText-2 and GSM8K.
"""

import os
import sys
import math
import re
import torch
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

try:
    import tiktoken
    from datasets import load_dataset
except ImportError:
    print("Run: pip install tiktoken datasets")
    sys.exit(1)


def setup_device():
    try:
        import torch_xla.core.xla_model as xm
        if os.environ.get("COLAB_TPU_ADDR") or os.environ.get("XRT_TPU_CONFIG") or os.environ.get("TPU_NAME"):
            return xm.xla_device()
    except ImportError:
        pass

    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


_DIGIT_SPLIT_RE = re.compile(r'(?<=\d)(?=\d)')


def split_digits(text: str) -> str:
    """Insert spaces between consecutive digits to help math generalization."""
    return _DIGIT_SPLIT_RE.sub(' ', text)


class BPETokenizer:
    def __init__(self, digit_split: bool = False):
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab
        self.digit_split = digit_split

    def _preprocess(self, text: str) -> str:
        if not self.digit_split:
            return text
        return split_digits(text)
    
    def encode(self, text: str, max_len: int = 512):
        text = self._preprocess(text)
        return self.enc.encode(text, allowed_special=set())[:max_len]
    
    def decode(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return self.enc.decode(tokens)


def eval_wikitext(model, tokenizer, device, max_samples=100, seq_len=256):
    """Evaluate perplexity on WikiText-2."""
    print("\n" + "="*50)
    print("  WIKITEXT-2 PERPLEXITY")
    print("="*50)
    
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [item['text'] for item in dataset if len(item['text'].strip()) > 50][:max_samples]
    
    print(f"Evaluating on {len(texts)} samples...")
    
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for i, text in enumerate(texts):
            tokens = tokenizer.encode(text, seq_len + 1)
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
    
    perplexity = math.exp(total_loss / total_tokens)
    print(f"  Perplexity: {perplexity:.2f}")
    return perplexity


def normalize_digits(text: str) -> str:
    """Collapse whitespace between digits (e.g., '2 0' -> '20')."""
    return re.sub(r'(?<=\d)\s+(?=\d)', '', text)


def extract_answer(text: str) -> str:
    text = normalize_digits(text)
    patterns = [
        r'####\s*(\d+)',
        r'answer is[:\s]*(\d+)',
        r'=\s*(\d+)$',
        r'(\d+)\s*$',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    numbers = re.findall(r'\d+', text)
    return numbers[-1] if numbers else ""


def eval_gsm8k(model, tokenizer, device, max_samples=30, greedy=False):
    """Evaluate on GSM8K."""
    print("\n" + "="*50)
    print("  GSM8K ACCURACY")
    print("="*50)
    
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    print(f"Evaluating on {len(dataset)} problems...")
    
    model.eval()
    correct = 0
    
    for i, item in enumerate(dataset):
        question = item['question']
        gold = re.search(r'####\s*(\d+)', item['answer'])
        gold = gold.group(1) if gold else ""
        
        prompt = f"Question: {question}\nAnswer:\n####"
        tokens = tokenizer.encode(prompt, 300)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
        
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=100,
                temperature=0.1,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                do_hebbian=False,
                greedy=greedy,
            )
        
        response = tokenizer.decode(output[0][len(tokens):])
        pred = extract_answer(response)
        
        if pred == gold:
            correct += 1
        
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(dataset)} | Acc: {correct/(i+1)*100:.1f}%")
    
    accuracy = correct / len(dataset) * 100
    print(f"  Final Accuracy: {accuracy:.1f}%")
    return accuracy


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="neuro_bpe.pt")
    parser.add_argument("--wikitext_samples", type=int, default=100)
    parser.add_argument("--gsm8k_samples", type=int, default=30)
    parser.add_argument(
        "--digit_split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Split digit sequences for math-friendly BPE",
    )
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding")
    args = parser.parse_args()
    
    device = setup_device()
    print(f"Device: {device}")
    
    tokenizer = BPETokenizer(digit_split=args.digit_split)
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
    
    # Run evals
    ppl = eval_wikitext(model, tokenizer, device, args.wikitext_samples)
    acc = eval_gsm8k(model, tokenizer, device, args.gsm8k_samples, greedy=args.greedy)
    
    print("\n" + "="*50)
    print("  FINAL RESULTS")
    print("="*50)
    print(f"  WikiText-2 Perplexity: {ppl:.2f}")
    print(f"  GSM8K Accuracy: {acc:.1f}%")
    print("="*50)


if __name__ == "__main__":
    main()
