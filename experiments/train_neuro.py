#!/usr/bin/env python3
"""
Train NeuroLLM on TinyStories + GSM8K.
Optimized for Apple M4 Macs with MPS.

Supports:
- Character-level or BPE tokenization
- 3-stage curriculum: pretrain → arithmetic → finetune (GSM8K)
"""

import os
import sys
import argparse
import re
import json
import time
import gc
import random
from pathlib import Path
from typing import List, Union

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

DATA_DIR = Path(__file__).parent / "data"

_DIGIT_SPLIT_RE = re.compile(r'(?<=\d)(?=\d)')


def setup_device():
    """Setup device with MPS optimizations."""
    try:
        import torch_xla.core.xla_model as xm
        if os.environ.get("COLAB_TPU_ADDR") or os.environ.get("XRT_TPU_CONFIG") or os.environ.get("TPU_NAME"):
            print("Device: TPU (XLA)")
            return xm.xla_device()
    except ImportError:
        pass

    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        print("Device: Apple MPS")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print(f"Device: CUDA")
        return torch.device("cuda")
    print("Device: CPU")
    return torch.device("cpu")


def optimizer_step(optimizer, device):
    """Optimizer step with optional XLA support."""
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.optimizer_step(optimizer)
        xm.mark_step()
    else:
        optimizer.step()


class CharTokenizer:
    """Character-level tokenizer."""
    def __init__(self):
        self.vocab_size = 512
        self.pad_id = 0
        self.name = "char"
    
    def encode(self, text: str, max_len: int = 256) -> List[int]:
        tokens = []
        for c in text[:max_len]:
            tokens.append(min(ord(c), 510) + 1)
        return tokens
    
    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return ''.join(chr(max(0, t - 1)) for t in tokens if t > 0)
    
    def pad(self, tokens: List[int], length: int) -> List[int]:
        return (tokens + [self.pad_id] * length)[:length]


def split_digits(text: str) -> str:
    """Insert spaces between consecutive digits to help math generalization."""
    return _DIGIT_SPLIT_RE.sub(' ', text)


class BPETokenizer:
    """BPE tokenizer using tiktoken (GPT-2)."""

    def __init__(self, digit_split: bool = True):
        if not HAS_TIKTOKEN:
            raise RuntimeError("tiktoken required for BPE: pip install tiktoken")
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab  # 50257
        self.pad_id = self.enc.eot_token
        self.eos_id = self.enc.eot_token
        self.digit_split = digit_split
        self.name = "bpe"

    def _preprocess(self, text: str) -> str:
        if not self.digit_split:
            return text
        return split_digits(text)

    def encode(self, text: str, max_len: int = 512) -> List[int]:
        text = self._preprocess(text)
        tokens = self.enc.encode(text, allowed_special=set())
        return tokens[:max_len]

    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        # Filter out pad tokens
        tokens = [t for t in tokens if t != self.pad_id]
        return self.enc.decode(tokens)

    def pad(self, tokens: List[int], length: int) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [self.pad_id] * (length - len(tokens))


Tokenizer = Union[CharTokenizer, BPETokenizer]


class TextDataset(Dataset):
    """Simple text dataset."""
    def __init__(self, texts: List[str], tokenizer, max_len: int = 256):
        self.texts = [t for t in texts if len(t) > 30]
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        tokens = self.tokenizer.encode(self.texts[idx], self.max_len)
        tokens = self.tokenizer.pad(tokens, self.max_len)
        return {
            'input_ids': torch.tensor(tokens[:-1], dtype=torch.long),
            'labels': torch.tensor(tokens[1:], dtype=torch.long),
        }


def digits_to_ids(number_text: str, max_digits: int) -> List[int]:
    """Encode answer digits right-to-left with pad=0."""
    digits = [c for c in str(number_text) if c.isdigit()]
    ids = []
    for i in range(max_digits):
        if i < len(digits):
            ids.append(int(digits[-1 - i]) + 1)
        else:
            ids.append(0)
    return ids


def raw_add_trace(a: int, b: int, max_digits: int) -> List[int]:
    """Per-digit raw sums (da + db + carry_in), right-to-left."""
    trace = []
    carry = 0
    for i in range(max_digits):
        da = (a // (10 ** i)) % 10
        db = (b // (10 ** i)) % 10
        raw_sum = da + db + carry
        trace.append(raw_sum)
        carry = 1 if raw_sum >= 10 else 0
    return trace


def raw_sub_trace(a: int, b: int, max_digits: int) -> List[int]:
    """Per-digit raw diffs (da - db - borrow_in), offset by +9."""
    trace = []
    borrow = 0
    for i in range(max_digits):
        da = (a // (10 ** i)) % 10
        db = (b // (10 ** i)) % 10
        raw_diff = da - db - borrow
        trace.append(raw_diff + 9)
        borrow = 1 if raw_diff < 0 else 0
    return trace


def generate_arithmetic_batch(
    tokenizer: Tokenizer,
    batch_size: int,
    max_len: int,
    max_digits: int,
    ops: List[str],
    calc_max_digits: int,
    answer_only_loss: bool = True,
    stage: str = "mixed",
):
    """Generate a synthetic arithmetic batch with trace targets.
    
    Args:
        stage: Curriculum stage - "1digit", "2digit_nocarry", "2digit", "3digit", or "mixed"
        
    If answer_only_loss=True, prompt tokens are masked with -100 so loss
    is only computed on answer digits (much more efficient learning).
    """
    texts = []
    prompts = []  # Store prompts separately for masking
    calc_targets = []
    trace_targets = []

    for _ in range(batch_size):
        op = random.choice(ops)
        if op not in {"+", "-", "*"}:
            op = "+"
        
        # Curriculum: determine digit range based on stage
        if stage == "1digit":
            digits_a = 1
            digits_b = 1
        elif stage == "2digit_nocarry":
            # 2-digit with no carry (ones sum < 10, tens sum < 10)
            digits_a = 2
            digits_b = 2
        elif stage == "2digit":
            digits_a = random.randint(1, 2)
            digits_b = random.randint(1, 2)
        elif stage == "3digit":
            digits_a = random.randint(1, 3)
            digits_b = random.randint(1, 3)
        else:  # mixed - use max_digits
            digits_a = random.randint(1, max_digits)
            digits_b = random.randint(1, max_digits)

        def sample_number(num_digits: int) -> int:
            if num_digits == 1:
                return random.randint(0, 9)
            low = 10 ** (num_digits - 1)
            high = (10 ** num_digits) - 1
            return random.randint(low, high)

        a = sample_number(digits_a)
        b = sample_number(digits_b)
        
        # For 2digit_nocarry, ensure no carry
        if stage == "2digit_nocarry" and op == "+":
            # ones digit sum < 10, tens digit sum < 10
            a_ones = a % 10
            b_ones = b % 10
            a_tens = (a // 10) % 10
            b_tens = (b // 10) % 10
            
            # Adjust to avoid carry
            if a_ones + b_ones >= 10:
                b = (b // 10) * 10 + (9 - a_ones)
            if a_tens + b_tens >= 10:
                b = (9 - a_tens) * 10 + (b % 10)
            b = max(10, b)  # Ensure still 2-digit

        if op == "-":
            if a < b:
                a, b = b, a
            answer = a - b
            trace = raw_sub_trace(a, b, calc_max_digits)
        elif op == "*":
            answer = a * b
            trace = raw_add_trace(a, b, calc_max_digits)  # Placeholder trace for mul
        else:
            answer = a + b
            trace = raw_add_trace(a, b, calc_max_digits)

        # Format: "Question: A op B\nAnswer:\n#### ANS"
        prompt = f"Question: {a} {op} {b}\nAnswer:\n####"
        full_text = f"{prompt} {answer}"
        
        prompts.append(prompt)
        texts.append(full_text)
        calc_targets.append(digits_to_ids(str(answer), calc_max_digits))
        trace_targets.append(trace)

    input_ids = []
    labels = []
    
    for i, text in enumerate(texts):
        tokens = tokenizer.encode(text, max_len)
        tokens = tokenizer.pad(tokens, max_len)
        
        inp = tokens[:-1]
        lbl = tokens[1:]
        
        if answer_only_loss:
            # Find where the answer starts (after "####")
            prompt_tokens = tokenizer.encode(prompts[i], max_len)
            split_idx = len(prompt_tokens)
            
            # Mask prompt tokens with -100 (ignored by cross_entropy)
            masked_lbl = []
            for j, token in enumerate(lbl):
                # Tokens before split_idx-1 are prompt, mask them
                # Also mask padding
                if j < (split_idx - 1) or token == tokenizer.pad_id:
                    masked_lbl.append(-100)
                else:
                    masked_lbl.append(token)
            lbl = masked_lbl
        
        input_ids.append(inp)
        labels.append(lbl)

    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "calc_targets": torch.tensor(calc_targets, dtype=torch.long),
        "trace_targets": torch.tensor(trace_targets, dtype=torch.long),
    }
    return batch


def greedy_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int = None,
    pad_id: int = None,
) -> torch.Tensor:
    """Greedy decode for evaluation."""
    model.eval()
    curr_ids = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(curr_ids)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            curr_ids = torch.cat([curr_ids, next_token], dim=1)
            
            # Stop if all sequences hit EOS
            if eos_id is not None:
                if (next_token.squeeze(-1) == eos_id).all():
                    break
    
    model.train()
    return curr_ids


def eval_arithmetic(
    model,
    tokenizer: Tokenizer,
    device,
    max_digits: int = 3,
    ops: List[str] = None,
    n_samples: int = 50,
    verbose: bool = True,
) -> dict:
    """Evaluate arithmetic accuracy with greedy decoding.
    
    Returns dict with exact_acc, first_digit_acc, and sample outputs.
    """
    ops = ops or ["+", "-"]
    correct = 0
    first_digit_correct = 0
    samples = []
    
    model.eval()
    
    for i in range(n_samples):
        # Generate a problem
        op = random.choice(ops)
        digits_a = random.randint(1, max_digits)
        digits_b = random.randint(1, max_digits)
        
        def sample_number(num_digits: int) -> int:
            if num_digits == 1:
                return random.randint(0, 9)
            return random.randint(10 ** (num_digits - 1), (10 ** num_digits) - 1)
        
        a = sample_number(digits_a)
        b = sample_number(digits_b)
        
        if op == "-" and a < b:
            a, b = b, a
        
        if op == "+":
            answer = a + b
        elif op == "-":
            answer = a - b
        elif op == "*":
            answer = a * b
        else:
            answer = a + b
        
        gold = str(answer)
        prompt = f"Question: {a} {op} {b}\nAnswer:\n####"
        
        # Encode and generate
        prompt_tokens = tokenizer.encode(prompt, 64)
        input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
        
        # Generate up to 10 tokens for the answer
        output = greedy_generate(
            model, input_ids,
            max_new_tokens=10,
            eos_id=getattr(tokenizer, 'eos_id', None),
            pad_id=tokenizer.pad_id,
        )
        
        # Decode generated tokens
        new_tokens = output[0, len(prompt_tokens):].tolist()
        
        # Stop at EOS or pad
        eos_id = getattr(tokenizer, 'eos_id', tokenizer.pad_id)
        if eos_id in new_tokens:
            new_tokens = new_tokens[:new_tokens.index(eos_id)]
        if tokenizer.pad_id in new_tokens:
            new_tokens = new_tokens[:new_tokens.index(tokenizer.pad_id)]
        
        pred = tokenizer.decode(new_tokens).strip()
        
        # Extract just digits from prediction
        pred_digits = ''.join(c for c in pred if c.isdigit() or c == '-')
        
        # Check exact match
        is_correct = (pred_digits == gold)
        if is_correct:
            correct += 1
        
        # Check first digit
        if len(pred_digits) > 0 and len(gold) > 0:
            if pred_digits[0] == gold[0]:
                first_digit_correct += 1
        
        # Store samples for display
        if i < 5:
            samples.append({
                "prompt": f"{a} {op} {b}",
                "gold": gold,
                "pred": pred_digits,
                "correct": is_correct,
            })
    
    model.train()
    
    exact_acc = correct / n_samples * 100
    first_acc = first_digit_correct / n_samples * 100
    
    if verbose:
        print(f"\n  Eval: Exact={exact_acc:.1f}% | 1st-digit={first_acc:.1f}%")
        for s in samples[:3]:
            status = "✓" if s["correct"] else "✗"
            print(f"    {status} {s['prompt']} = {s['pred']} (gold: {s['gold']})")
    
    return {
        "exact_acc": exact_acc,
        "first_digit_acc": first_acc,
        "samples": samples,
    }


def build_optimizer(model: NeuroLLM, lr: float, arith_lr_mult: float) -> AdamW:
    """Build optimizer with optional higher LR for symbolic/calc modules."""
    if arith_lr_mult <= 1.0:
        return AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    base_params = []
    sym_params = []
    for name, param in model.named_parameters():
        if any(key in name for key in ("symbolic", "causal", "calc_head", "trace_head")):
            sym_params.append(param)
        else:
            base_params.append(param)

    return AdamW(
        [
            {"params": base_params, "lr": lr},
            {"params": sym_params, "lr": lr * arith_lr_mult},
        ],
        weight_decay=0.01,
    )


def load_tinystories(max_samples: int | None = None) -> List[str]:
    """Load TinyStories dataset."""
    path = DATA_DIR / "tinystories.txt"
    if not path.exists():
        print(f"Error: {path} not found. Run download first.")
        return []
    
    print(f"Loading TinyStories from {path}...")
    with open(path, 'r', errors='ignore') as f:
        content = f.read()
    
    stories = [s.strip() for s in content.split('---STORY---') if s.strip()]
    if max_samples and max_samples > 0:
        stories = stories[:max_samples]
    
    print(f"Loaded {len(stories)} stories")
    return stories


def extract_gsm8k_answer(answer_text: str) -> str:
    """Extract final answer from GSM8K solution text."""
    match = re.search(r'####\s*(\d+)', answer_text)
    if match:
        return match.group(1)
    numbers = re.findall(r'\d+', answer_text)
    return numbers[-1] if numbers else ""


def load_gsm8k(answer_only: bool = False, path: Path | None = None) -> List[str]:
    """Load GSM8K as formatted text."""
    if path is None:
        path = DATA_DIR / "gsm8k_train.jsonl"
    if not path.exists():
        print(f"Error: {path} not found.")
        return []
    
    print(f"Loading GSM8K from {path}...")
    texts = []
    with open(path, 'r') as f:
        for line in f:
            data = json.loads(line)
            if answer_only:
                final = extract_gsm8k_answer(data["answer"])
                if final:
                    text = f"Question: {data['question']}\nAnswer:\n#### {final}"
                else:
                    text = f"Question: {data['question']}\nAnswer: {data['answer']}"
            else:
                text = f"Question: {data['question']}\nAnswer: {data['answer']}"
            texts.append(text)
    
    print(f"Loaded {len(texts)} problems")
    return texts


def train_epoch(
    model,
    dataloader,
    optimizer,
    device,
    epoch,
    tokenizer: Tokenizer = None,
    do_hebbian: bool = True,
    arith_aux: bool = False,
    arith_every: int = 10,
    arith_ops: List[str] | None = None,
    arith_max_digits: int = 3,
    aux_weight: float = 0.3,
    calc_weight: float = 0.5,
    trace_weight: float = 0.5,
    aux_debug: bool = False,
    eval_every: int = 0,
    use_curriculum: bool = False,
):
    """Train one epoch."""
    model.train()
    total_loss = 0
    total_batches = 0
    start = time.time()
    arith_ops = arith_ops or ["+", "-"]
    total_batches_in_epoch = len(dataloader)
    
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        loss, _ = model.forward_loss(input_ids, labels)

        if arith_aux and tokenizer and arith_every > 0 and (batch_idx + 1) % arith_every == 0:
            # Curriculum: determine stage based on progress
            if use_curriculum:
                progress = batch_idx / total_batches_in_epoch
                if progress < 0.25:
                    stage = "1digit"
                elif progress < 0.5:
                    stage = "2digit_nocarry"
                elif progress < 0.75:
                    stage = "2digit"
                else:
                    stage = "3digit"
            else:
                stage = "mixed"
            
            arith_batch = generate_arithmetic_batch(
                tokenizer=tokenizer,
                batch_size=input_ids.size(0),
                max_len=input_ids.size(1) + 1,
                max_digits=arith_max_digits,
                ops=arith_ops,
                calc_max_digits=model.calc_max_digits,
                stage=stage,
            )
            arith_input = arith_batch["input_ids"].to(device)
            arith_labels = arith_batch["labels"].to(device)
            calc_targets = arith_batch["calc_targets"].to(device)
            trace_targets = arith_batch["trace_targets"].to(device)

            if aux_debug:
                calc_min = int(calc_targets.min().item())
                calc_max = int(calc_targets.max().item())
                trace_min = int(trace_targets.min().item())
                trace_max = int(trace_targets.max().item())
                print(
                    f"  [aux] calc_targets range={calc_min}..{calc_max} "
                    f"trace_targets range={trace_min}..{trace_max}"
                )

            calc_targets = torch.clamp(calc_targets, 0, model.calc_vocab_size - 1)
            trace_targets = torch.clamp(trace_targets, 0, model.trace_vocab_size - 1)

            arith_logits, aux = model.forward(
                arith_input,
                return_aux=True,
                force_symbolic=True,
                force_causal=True,
            )
            # Use ignore_index=-100 for answer-only loss (masked prompt tokens)
            arith_lm_loss = F.cross_entropy(
                arith_logits.reshape(-1, model.vocab_size),
                arith_labels.reshape(-1),
                ignore_index=-100,
            )
            calc_logits = aux["calc_logits"]
            trace_logits = aux["trace_logits"]
            calc_loss = F.cross_entropy(
                calc_logits.reshape(-1, model.calc_vocab_size),
                calc_targets.reshape(-1),
                ignore_index=0,
            )
            trace_loss = F.cross_entropy(
                trace_logits.reshape(-1, model.trace_vocab_size),
                trace_targets.reshape(-1),
            )
            aux_loss = arith_lm_loss + (calc_weight * calc_loss) + (trace_weight * trace_loss)
            loss = loss + (aux_weight * aux_loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        if do_hebbian:
            model.hebbian_update()
        
        total_loss += loss.item()
        total_batches += 1
        
        # Clear memory every 50 batches to prevent accumulation
        if (batch_idx + 1) % 50 == 0:
            elapsed = time.time() - start
            avg_loss = total_loss / total_batches
            print(f"  Batch {batch_idx+1}/{len(dataloader)} | Loss: {avg_loss:.4f} | {elapsed:.1f}s")
            
            # Clear caches to prevent memory growth
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            
            # Reset layer states to prevent accumulation
            for layer in model.layers:
                layer.last_activations = None
                layer.reset()
        
        # Periodic evaluation
        if eval_every > 0 and tokenizer is not None and (batch_idx + 1) % eval_every == 0:
            eval_arithmetic(
                model, tokenizer, device,
                max_digits=arith_max_digits,
                ops=arith_ops,
                n_samples=25,
                verbose=True,
            )
            model.train()
    
    return total_loss / total_batches


def train(
    model,
    train_texts: List[str],
    device,
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 1e-4,
    max_len: int = 256,
    save_path: str = "neuro_checkpoint.pt",
    tokenizer: Tokenizer = None,
    arith_aux: bool = False,
    arith_every: int = 10,
    arith_ops: List[str] | None = None,
    arith_max_digits: int = 3,
    aux_weight: float = 0.3,
    calc_weight: float = 0.5,
    trace_weight: float = 0.5,
    arith_lr_mult: float = 1.0,
    aux_debug: bool = False,
    eval_every: int = 0,
    use_curriculum: bool = False,
):
    """Full training loop."""
    if tokenizer is None:
        tokenizer = CharTokenizer()
    dataset = TextDataset(train_texts, tokenizer, max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    optimizer = build_optimizer(model, lr=lr, arith_lr_mult=arith_lr_mult if arith_aux else 1.0)
    
    print(f"\nTraining on {len(dataset)} samples")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {lr}")
    
    for epoch in range(1, epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{epochs}")
        print(f"{'='*50}")
        
        loss = train_epoch(
            model,
            dataloader,
            optimizer,
            device,
            epoch,
            tokenizer=tokenizer,
            arith_aux=arith_aux,
            arith_every=arith_every,
            arith_ops=arith_ops,
            arith_max_digits=arith_max_digits,
            aux_weight=aux_weight,
            calc_weight=calc_weight,
            trace_weight=trace_weight,
            aux_debug=aux_debug,
            eval_every=eval_every,
            use_curriculum=use_curriculum,
        )
        print(f"Epoch {epoch} Loss: {loss:.4f}")
        
        # Save
        model.save(save_path)
        print(f"Saved to {save_path}")
        
        # Stats
        stats = model.get_stats()
        print(f"Hebbian updates: {stats['hebbian_updates']}")
        
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def generate_sample(model, tokenizer, device, prompt="Once upon a time"):
    """Generate a sample."""
    model.eval()
    tokens = tokenizer.encode(prompt, 50)
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    
    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=100, temperature=0.8)
    
    return tokenizer.decode(output[0])


def main():
    parser = argparse.ArgumentParser(description="Train NeuroLLM with curriculum learning")
    parser.add_argument(
        "--phase",
        choices=["pretrain", "arithmetic", "finetune", "both"],
        default="both",
        help="Training phase: pretrain (TinyStories), arithmetic, finetune (GSM8K), or both (pretrain+finetune)",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--size", choices=["tiny", "small"], default="tiny")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None, help="Load from checkpoint")
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint path")
    parser.add_argument(
        "--tokenizer",
        choices=["char", "bpe"],
        default="char",
        help="Tokenizer type: char (character-level) or bpe (GPT-2 BPE)",
    )
    parser.add_argument(
        "--digit_split",
        action="store_true",
        default=True,
        help="Split digits for BPE tokenizer (helps math)",
    )
    parser.add_argument(
        "--gsm8k_answer_only",
        action="store_true",
        help="Train GSM8K on final answer only with #### marker",
    )
    parser.add_argument("--gsm8k_path", type=str, default=None)
    parser.add_argument(
        "--arith_aux",
        action="store_true",
        help="Mix in synthetic arithmetic batches with auxiliary losses",
    )
    parser.add_argument("--arith_every", type=int, default=10)
    parser.add_argument("--arith_max_digits", type=int, default=3)
    parser.add_argument("--arith_ops", type=str, default="+,-")
    parser.add_argument("--aux_weight", type=float, default=0.3)
    parser.add_argument("--calc_weight", type=float, default=0.5)
    parser.add_argument("--trace_weight", type=float, default=0.5)
    parser.add_argument("--arith_lr_mult", type=float, default=3.0)
    parser.add_argument("--aux_debug", action="store_true")
    parser.add_argument(
        "--arith_samples",
        type=int,
        default=50000,
        help="Number of arithmetic problems to generate for arithmetic phase",
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=500,
        help="Evaluate arithmetic accuracy every N batches (0 to disable)",
    )
    args = parser.parse_args()

    arith_ops = [op.strip() for op in args.arith_ops.split(",") if op.strip()]

    device = setup_device()

    # Initialize tokenizer
    if args.tokenizer == "bpe":
        if not HAS_TIKTOKEN:
            print("ERROR: tiktoken required for BPE tokenizer. Run: pip install tiktoken")
            sys.exit(1)
        tokenizer = BPETokenizer(digit_split=args.digit_split)
        print(f"Tokenizer: BPE (GPT-2, vocab={tokenizer.vocab_size:,}, digit_split={args.digit_split})")
    else:
        tokenizer = CharTokenizer()
        print(f"Tokenizer: Character-level (vocab={tokenizer.vocab_size})")

    # Create or load model
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"Loading from {args.checkpoint}")
        model = NeuroLLM.load(args.checkpoint, device)
        # Check vocab size compatibility
        if model.vocab_size != tokenizer.vocab_size:
            print(f"WARNING: Model vocab_size ({model.vocab_size}) != tokenizer vocab_size ({tokenizer.vocab_size})")
            print("         This may cause errors. Consider using matching tokenizer.")
    else:
        print(f"Creating NeuroLLM ({args.size})")
        model = NeuroLLM.create(vocab_size=tokenizer.vocab_size, size=args.size)

    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    # Determine output path
    def get_output_path(default_name: str) -> str:
        if args.output:
            return args.output
        return default_name

    # Phase 1: Pre-train on TinyStories
    if args.phase in ["pretrain", "both"]:
        print("\n" + "=" * 60)
        print("PHASE 1: Pre-training on TinyStories")
        print("=" * 60)

        stories = load_tinystories(args.max_samples)
        if stories:
            output_path = get_output_path("neuro_pretrained.pt")
            train(
                model,
                stories,
                device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                save_path=output_path,
                tokenizer=tokenizer,
            )

            # Sample
            print("\nSample generation:")
            print(generate_sample(model, tokenizer, device))

    # Phase 2: Pure Arithmetic Training
    if args.phase == "arithmetic":
        print("\n" + "=" * 60)
        print("PHASE 2: Arithmetic Training")
        print("=" * 60)

        # Generate arithmetic problems
        print(f"Generating {args.arith_samples:,} arithmetic problems...")
        arith_texts = []
        for _ in range(args.arith_samples):
            op = random.choice(arith_ops)
            digits_a = random.randint(1, args.arith_max_digits)
            digits_b = random.randint(1, args.arith_max_digits)

            def sample_number(num_digits: int) -> int:
                if num_digits == 1:
                    return random.randint(0, 9)
                low = 10 ** (num_digits - 1)
                high = (10 ** num_digits) - 1
                return random.randint(low, high)

            a = sample_number(digits_a)
            b = sample_number(digits_b)

            if op == "-" and a < b:
                a, b = b, a

            if op == "+":
                answer = a + b
            elif op == "-":
                answer = a - b
            elif op == "*":
                answer = a * b
            else:
                answer = a + b

            text = f"Question: {a} {op} {b}\nAnswer:\n#### {answer}"
            arith_texts.append(text)

        print(f"Generated {len(arith_texts):,} problems")

        output_path = get_output_path("neuro_arith.pt")
        train(
            model,
            arith_texts,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_len=128,
            save_path=output_path,
            tokenizer=tokenizer,
            arith_aux=True,
            arith_every=1,  # Aux loss on every batch for pure arithmetic
            arith_ops=arith_ops,
            arith_max_digits=args.arith_max_digits,
            aux_weight=args.aux_weight,
            calc_weight=args.calc_weight,
            trace_weight=args.trace_weight,
            arith_lr_mult=args.arith_lr_mult,
            aux_debug=args.aux_debug,
            eval_every=args.eval_every,
        )

        # Test arithmetic
        print("\nArithmetic sample:")
        prompt = "Question: 23 + 45\nAnswer:\n####"
        print(generate_sample(model, tokenizer, device, prompt=prompt))

    # Phase 3: Fine-tune on GSM8K
    if args.phase in ["finetune", "both"]:
        print("\n" + "=" * 60)
        print("PHASE 3: Fine-tuning on GSM8K")
        print("=" * 60)

        gsm8k_path = Path(args.gsm8k_path) if args.gsm8k_path else None
        problems = load_gsm8k(answer_only=args.gsm8k_answer_only, path=gsm8k_path)
        if problems:
            output_path = get_output_path("neuro_finetuned.pt")
            train(
                model,
                problems,
                device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr * 0.5,  # Lower LR for fine-tuning
                max_len=512,
                save_path=output_path,
                tokenizer=tokenizer,
                arith_aux=args.arith_aux,
                arith_every=args.arith_every,
                arith_ops=arith_ops,
                arith_max_digits=args.arith_max_digits,
                aux_weight=args.aux_weight,
                calc_weight=args.calc_weight,
                trace_weight=args.trace_weight,
                arith_lr_mult=args.arith_lr_mult,
                aux_debug=args.aux_debug,
            )

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print(model.get_stats())


if __name__ == "__main__":
    main()

