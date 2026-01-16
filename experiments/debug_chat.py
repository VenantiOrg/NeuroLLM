#!/usr/bin/env python3
"""Debug script to test model generation."""

import os
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

import tiktoken

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# Load model
checkpoint = "neuro_english (1).pt"
print(f"Loading {checkpoint}...")
model = NeuroLLM.load(checkpoint, device)
model.eval()

# Tokenizer
enc = tiktoken.get_encoding("gpt2")
print(f"Vocab size: {enc.n_vocab}")

# Test prompts matching training format exactly
prompts = [
    "Question: Write the lowercase of 'A'.\nAnswer: ",
    "Question: What letter comes after B?\nAnswer: ",
    "User: Hello!\nAssistant: ",
]

for prompt in prompts:
    print(f"\n{'='*60}")
    print(f"Prompt: {repr(prompt)}")
    
    tokens = enc.encode(prompt)
    print(f"Tokens: {tokens}")
    
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    
    # Generate
    with torch.no_grad():
        model.reset_predictive_state()
        
        for i in range(20):  # Generate 20 tokens
            logits = model(input_ids, force_symbolic=True, force_causal=True)
            next_logits = logits[:, -1, :]
            
            # Get top 5 predictions
            top5_vals, top5_idx = torch.topk(next_logits, 5)
            top5_probs = torch.softmax(top5_vals, dim=-1)
            
            if i == 0:
                print(f"First token predictions:")
                for j in range(5):
                    tok_id = top5_idx[0, j].item()
                    prob = top5_probs[0, j].item()
                    decoded = enc.decode([tok_id])
                    print(f"  {j+1}. {repr(decoded)} (id={tok_id}, prob={prob:.3f})")
            
            # Sample (or argmax for debugging)
            next_token = next_logits.argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Decode new token
            new_tok = enc.decode([next_token.item()])
            if i < 10:
                print(f"  Generated[{i}]: {repr(new_tok)} (id={next_token.item()})")
    
    # Final output
    output_tokens = input_ids[0, len(tokens):].tolist()
    output_text = enc.decode(output_tokens)
    print(f"\nFull output: {repr(output_text)}")
