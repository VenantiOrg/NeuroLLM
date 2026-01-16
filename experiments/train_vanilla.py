#!/usr/bin/env python3
"""
Minimal Vanilla Transformer Training on Addition.
Used to verify if the task/data is learnable without NeuroLLM features.
"""

import torch
import torch.nn as nn
import random
import time

# ============================================================
# TOKENIZER (Same as before)
# ============================================================
class ArithmeticTokenizer:
    def __init__(self):
        tokens = ['<pad>', '<eos>', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', '-', '*', '=', '<', '>', ',', '[', ']', '(', ')', '?']
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.vocab_size = len(tokens)
    def encode(self, text): return [self.vocab.get(c, self.vocab['?']) for c in text]
    def decode(self, tokens): return ''.join(self.id_to_token.get(t, '') for t in tokens if t != 0)

# ============================================================
# VANILLA TRANSFORMER
# ============================================================
class VanillaTransformer(nn.Module):
    def __init__(self, vocab_size, dim=128, num_heads=4, num_layers=2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(128, dim)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, batch_first=True),
            num_layers=num_layers
        )
        self.head = nn.Linear(dim, vocab_size)
    
    def forward(self, x):
        b, s = x.shape
        pos = torch.arange(s, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        
        # Causal mask
        mask = torch.triu(torch.ones(s, s, device=x.device) * float('-inf'), diagonal=1)
        
        h = self.layers(h, mask=mask)
        return self.head(h)

# ============================================================
# TRAIN LOOP
# ============================================================
def train():
    # device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device('cpu') # Force CPU to debug NaN
    tok = ArithmeticTokenizer()
    model = VanillaTransformer(tok.vocab_size).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4) # Lower LR
    
    print(f"Device: {device}")
    print("Training Vanilla Transformer on Addition...")
    
    for step in range(1, 1501):
        # Generate batch
        inputs, targets = [], []
        for _ in range(64):
            a, b = random.randint(10, 99), random.randint(10, 99)
            ex = f"{a}+{b}={a+b}"
            t = tok.encode(ex)
            # Pad to 12
            t += [0] * (12 - len(t))
            inputs.append(t[:-1])
            targets.append(t[1:])
        
        inp = torch.tensor(inputs, device=device)
        lbl = torch.tensor(targets, device=device)
        
        optim.zero_grad()
        logits = model(inp)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, tok.vocab_size), lbl.reshape(-1), ignore_index=0)
        if torch.isnan(loss):
            print(f"Step {step}: NaN loss!")
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # Clip gradients
        optim.step()
        
        if step % 200 == 0:
            print(f"Step {step} | Loss: {loss.item():.4f}")
            
            # Eval
            model.eval()
            correct = 0
            with torch.no_grad():
                for _ in range(10):
                    a, b = random.randint(10, 99), random.randint(10, 99)
                    p = f"{a}+{b}="
                    ans = str(a+b)
                    
                    curr = torch.tensor([tok.encode(p)], device=device)
                    for _ in range(4):
                        out = model(curr)
                        next_tok = out[0, -1].argmax().view(1, 1)
                        curr = torch.cat([curr, next_tok], dim=1)
                    
                    gen = tok.decode(curr[0].tolist()[len(p):])
                    if gen.startswith(ans): correct += 1
                    if _ == 0: print(f"  Sample: {p}{ans} -> {gen}")
            
            print(f"  Acc: {correct}/10 = {correct*10}%")
            model.train()

if __name__ == "__main__":
    train()
