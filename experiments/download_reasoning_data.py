#!/usr/bin/env python3
"""
Download and prepare reasoning datasets for NeuroLLM training.

Datasets:
1. GSM8K - Grade school math with chain-of-thought solutions
2. OpenMathInstruct - Math problems with step-by-step reasoning
3. ARC - Science reasoning questions

Run: python3.11 experiments/download_reasoning_data.py
"""

import json
from pathlib import Path
import torch
from typing import List, Dict

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False
    print("Installing 'datasets' library...")
    import subprocess
    subprocess.run(["pip", "install", "datasets"], check=True)
    from datasets import load_dataset


def download_gsm8k(output_dir: Path) -> List[Dict]:
    """Download GSM8K math reasoning dataset."""
    print("\n📥 Downloading GSM8K (Grade School Math)...")
    
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    
    samples = []
    for item in dataset:
        # Format as instruction-response pair
        sample = {
            "instruction": item["question"],
            "response": item["answer"],
            "type": "math_reasoning"
        }
        samples.append(sample)
    
    print(f"  ✓ Loaded {len(samples)} samples")
    return samples


def download_arc_easy(output_dir: Path) -> List[Dict]:
    """Download ARC-Easy science reasoning dataset."""
    print("\n📥 Downloading ARC-Easy (Science Reasoning)...")
    
    dataset = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    
    samples = []
    for item in dataset:
        # Format as instruction-response pair
        question = item["question"]
        choices = item["choices"]
        answer_key = item["answerKey"]
        
        # Format choices
        choice_text = "\n".join([f"{l}) {t}" for l, t in zip(choices["label"], choices["text"])])
        
        # Get correct answer text
        answer_idx = choices["label"].index(answer_key) if answer_key in choices["label"] else 0
        correct_answer = choices["text"][answer_idx]
        
        sample = {
            "instruction": f"{question}\n\nChoices:\n{choice_text}",
            "response": f"The answer is {answer_key}) {correct_answer}",
            "type": "science_reasoning"
        }
        samples.append(sample)
    
    print(f"  ✓ Loaded {len(samples)} samples")
    return samples


def download_logical_reasoning(output_dir: Path) -> List[Dict]:
    """Download logical reasoning samples."""
    print("\n📥 Downloading LogiQA (Logical Reasoning)...")
    
    try:
        dataset = load_dataset("lucasmccabe/logiqa", split="train")
        
        samples = []
        for item in dataset:
            context = item["context"]
            question = item["query"]
            options = item["options"]
            answer_idx = item["correct_option"]
            
            choice_text = "\n".join([f"{i+1}) {opt}" for i, opt in enumerate(options)])
            correct = options[answer_idx] if answer_idx < len(options) else options[0]
            
            sample = {
                "instruction": f"Context: {context}\n\nQuestion: {question}\n\nOptions:\n{choice_text}",
                "response": f"The answer is {answer_idx + 1}) {correct}",
                "type": "logical_reasoning"
            }
            samples.append(sample)
        
        print(f"  ✓ Loaded {len(samples)} samples")
        return samples
    except Exception as e:
        print(f"  ⚠ Could not load LogiQA: {e}")
        return []


def prepare_dataset(samples: List[Dict], tokenizer, max_length: int = 512) -> Dict:
    """Tokenize and prepare dataset for training."""
    print(f"\n🔧 Tokenizing {len(samples)} samples...")
    
    conversations = []
    for sample in samples:
        # Format as conversation
        text = f"### Instruction:\n{sample['instruction']}\n\n### Response:\n{sample['response']}"
        
        # Tokenize
        tokens = tokenizer.encode(text)
        
        # Pad/truncate
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
        else:
            tokens = tokens + [tokenizer.pad_id] * (max_length - len(tokens))
        
        conversations.append(torch.tensor(tokens))
    
    return {
        "conversations": conversations,
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
    }


def main():
    output_dir = Path(__file__).parent.parent / "data"
    output_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("NeuroLLM Reasoning Dataset Downloader")
    print("=" * 60)
    
    # Download datasets
    all_samples = []
    
    # GSM8K - Math reasoning
    gsm8k = download_gsm8k(output_dir)
    all_samples.extend(gsm8k)
    
    # ARC - Science reasoning
    arc = download_arc_easy(output_dir)
    all_samples.extend(arc)
    
    # LogiQA - Logical reasoning
    logiqa = download_logical_reasoning(output_dir)
    all_samples.extend(logiqa)
    
    print("\n" + "=" * 60)
    print(f"Total samples: {len(all_samples)}")
    print("=" * 60)
    
    # Save raw JSON
    json_path = output_dir / "reasoning_samples.json"
    with open(json_path, "w") as f:
        json.dump(all_samples, f, indent=2)
    print(f"\n✓ Saved raw JSON to {json_path}")
    
    # Tokenize if tokenizer available
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from neurallm.data.tokenizer import get_tokenizer
        
        tokenizer = get_tokenizer()
        dataset = prepare_dataset(all_samples, tokenizer)
        
        pt_path = output_dir / "reasoning_train.pt"
        torch.save(dataset, pt_path)
        print(f"✓ Saved tokenized dataset to {pt_path}")
        print(f"  - {len(dataset['conversations'])} conversations")
        print(f"  - vocab_size: {dataset['vocab_size']}")
        
    except Exception as e:
        print(f"\n⚠ Could not tokenize: {e}")
        print("  Run training script to tokenize on-the-fly")
    
    # Summary by type
    print("\n📊 Dataset Composition:")
    types = {}
    for s in all_samples:
        t = s.get("type", "unknown")
        types[t] = types.get(t, 0) + 1
    for t, count in sorted(types.items()):
        print(f"  - {t}: {count:,} samples")


if __name__ == "__main__":
    main()
