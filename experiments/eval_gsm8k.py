#!/usr/bin/env python3
"""
Evaluate NeuroLLM on GSM8K test set.

Measures:
- Exact match accuracy (final number)
- Generation quality
"""

import os
import sys
import re
import json
from pathlib import Path
from typing import List, Tuple

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM


DATA_DIR = Path(__file__).parent / "data"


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


class CharTokenizer:
    def __init__(self):
        self.vocab_size = 512
        self.pad_id = 0
    
    def encode(self, text: str, max_len: int = 512) -> List[int]:
        tokens = []
        for c in text[:max_len]:
            tokens.append(min(ord(c), 510) + 1)
        return tokens
    
    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return ''.join(chr(max(0, t - 1)) for t in tokens if t > 0)


def normalize_digits(text: str) -> str:
    """Collapse whitespace between digits (e.g., '2 0' -> '20')."""
    return re.sub(r'(?<=\d)\s+(?=\d)', '', text)


def extract_answer(text: str) -> str:
    """Extract final numerical answer from generated text."""
    text = normalize_digits(text)
    # Look for patterns like "#### 42" or just numbers at end
    patterns = [
        r'####\s*(\d+)',           # GSM8K format
        r'answer is[:\s]*(\d+)',   # Common format
        r'=\s*(\d+)$',             # Calculation result
        r'(\d+)\s*$',              # Last number
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)

    # Find all numbers and return last one
    numbers = re.findall(r'\d+', text)
    if numbers:
        return numbers[-1]

    return ""


def extract_gold_answer(answer_text: str) -> str:
    """Extract gold answer from GSM8K format."""
    # GSM8K uses "#### number" format
    match = re.search(r'####\s*(\d+)', answer_text)
    if match:
        return match.group(1)
    
    # Fallback: last number
    numbers = re.findall(r'\d+', answer_text)
    if numbers:
        return numbers[-1]
    
    return ""


def evaluate(
    model: NeuroLLM,
    tokenizer: CharTokenizer,
    device: torch.device,
    max_samples: int = 100,
    max_gen_tokens: int = 150,
    log_each: bool = True,
    log_file: str = "gsm8k_detailed_log.jsonl",
    greedy: bool = False,
):
    """Evaluate on GSM8K test set."""
    import gc
    
    # Load test set
    print("Loading GSM8K test set...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    print(f"Evaluating on {len(dataset)} problems...")
    print(f"Using device: {device}")
    
    model.eval()
    correct = 0
    total = 0
    results = []
    
    log_f = None
    if log_each:
        log_f = open(log_file, "w")

    for i, item in enumerate(dataset):
        question = item['question']
        gold_answer = extract_gold_answer(item['answer'])
        
        # Match training format and force GSM8K-style final answer marker
        prompt = f"Question: {question}\nAnswer:\n####"
        tokens = tokenizer.encode(prompt, 300)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
        
        # Generate
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_gen_tokens,
                temperature=0.1,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                do_hebbian=False,
                greedy=greedy,
            )
            generated = tokenizer.decode(output[0])
            response = tokenizer.decode(output[0][len(tokens):])
            
            # Clear immediately
            del output, input_ids
        
        pred_answer = extract_answer(response)

        if log_f is not None:
            log_f.write(json.dumps({
                "index": i,
                "question": question,
                "prompt": prompt,
                "gold_answer": gold_answer,
                "generated": generated,
                "response": response,
                "pred_answer": pred_answer,
                "correct": pred_answer == gold_answer,
            }) + "\n")
        
        is_correct = pred_answer == gold_answer
        if is_correct:
            correct += 1
        total += 1
        
        results.append({
            'question': question[:80],
            'gold': gold_answer,
            'pred': pred_answer,
            'correct': is_correct,
        })
        
        # Clear memory every 10 samples
        if (i + 1) % 10 == 0:
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            acc = correct / total * 100
            print(f"  {i+1}/{len(dataset)} | Acc: {acc:.1f}% ({correct}/{total})")
    
    final_acc = correct / total * 100
    
    print("\n" + "=" * 50)
    print(f"FINAL ACCURACY: {final_acc:.1f}% ({correct}/{total})")
    print("=" * 50)
    
    # Show some examples
    print("\nExamples:")
    for r in results[:5]:
        status = "✓" if r['correct'] else "✗"
        print(f"  {status} Gold: {r['gold']} | Pred: {r['pred']}")
    
    if log_f is not None:
        log_f.close()

    return final_acc, results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/neuro_finetuned.pt")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--size", default="tiny")
    parser.add_argument("--max_gen_tokens", type=int, default=150)
    parser.add_argument(
        "--log_each",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write a JSONL row per sample",
    )
    parser.add_argument("--log_file", default="gsm8k_detailed_log.jsonl")
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding")
    args = parser.parse_args()
    
    device = setup_device()
    print(f"Device: {device}")
    
    tokenizer = CharTokenizer()
    
    # Load model
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        print(f"Loading checkpoint: {args.checkpoint}")
        model = NeuroLLM.load(args.checkpoint, device)
    else:
        print(f"Checkpoint not found, creating new model")
        model = NeuroLLM.create(vocab_size=tokenizer.vocab_size, size=args.size)
    
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    
    # Evaluate
    accuracy, results = evaluate(
        model, tokenizer, device,
        max_samples=args.max_samples,
        max_gen_tokens=args.max_gen_tokens,
        log_each=args.log_each,
        log_file=args.log_file,
        greedy=args.greedy,
    )
    
    # Save results
    with open("gsm8k_results.json", "w") as f:
        json.dump({
            'accuracy': accuracy,
            'correct': sum(1 for r in results if r['correct']),
            'total': len(results),
            'results': results[:20],
        }, f, indent=2)
    
    print(f"\nResults saved to gsm8k_results.json")


if __name__ == "__main__":
    main()
