#!/usr/bin/env python3
"""
Chat with NeuroLLM.

Interactive chat that uses the model's self-learning capabilities
and optional reasoning layers (symbolic, causal, memory).

Prompts are formatted to match the training data:
- Conversation: "User: {input}\nAssistant:"
- Question mode: "Question: {input}\nAnswer:"
"""

import os
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from neurallm.models import NeuroLLM

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

END_TOKEN = "|"


def setup_device():
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class CharTokenizer:
    """Simple character tokenizer (for char-level models)."""
    def __init__(self):
        self.vocab_size = 512
        self.pad_id = 0
        self.eos_id = 0
    
    def encode(self, text: str, max_len: int = 512):
        tokens = [min(ord(c), 510) + 1 for c in text[:max_len]]
        return tokens
    
    def decode(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return ''.join(chr(max(0, t - 1)) for t in tokens if t > 0)


class BPETokenizer:
    """BPE tokenizer using tiktoken (GPT-2) - for BPE-trained models."""
    def __init__(self, digit_split: bool = False):
        if not HAS_TIKTOKEN:
            raise RuntimeError("tiktoken required: pip install tiktoken")
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab
        self.pad_id = self.enc.eot_token
        self.eos_id = self.enc.eot_token
    
    def encode(self, text: str, max_len: int = 512) -> List[int]:
        tokens = self.enc.encode(text, allowed_special=set())
        return tokens[:max_len]
    
    def decode(self, tokens) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        tokens = [t for t in tokens if t != self.pad_id]
        return self.enc.decode(tokens)
    
    def pad(self, tokens: List[int], length: int) -> List[int]:
        if len(tokens) >= length:
            return tokens[:length]
        return tokens + [self.pad_id] * (length - len(tokens))


def format_prompt(user_input: str, mode: str = "chat") -> str:
    """Format prompt to match training data format.
    
    Modes:
        chat: User: {input}\nAssistant:  (conversation style)
        question: Question: {input}\nAnswer:  (Q&A style)
        raw: {input}  (no formatting)
    """
    if mode == "chat":
        return f"User: {user_input}\nAssistant: "
    elif mode == "question":
        return f"Question: {user_input}\nAnswer: "
    else:
        return user_input


def generate_with_reasoning(
    model: NeuroLLM,
    prompt_tokens: torch.Tensor,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    force_symbolic: bool = False,
    force_causal: bool = False,
    do_hebbian: bool = True,
    stop_token_id: Optional[int] = None,
    stop_on_newline: bool = True,
) -> torch.Tensor:
    """
    Generate text with full reasoning layer support.
    
    Args:
        model: NeuroLLM model
        prompt_tokens: Input token IDs
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling
        top_p: Top-p (nucleus) sampling
        repetition_penalty: Penalty for repeating tokens
        force_symbolic: Force symbolic reasoning layer on
        force_causal: Force causal reasoning layer on
        do_hebbian: Apply Hebbian updates
        stop_token_id: Stop generation at this token
        stop_on_newline: Stop generation on newline (for single-turn)
        
    Returns:
        Generated token tensor
    """
    model.eval()
    tokens = prompt_tokens.clone()
    max_seq_len = getattr(model, 'max_seq_len', 512)
    
    # Get neuromodulation exploration rate if available
    exploration = 1.0
    if hasattr(model, 'neuromod'):
        exploration = model.neuromod.get_exploration_rate()
    
    for _ in range(max_new_tokens):
        if tokens.shape[1] >= max_seq_len:
            tokens = tokens[:, -max_seq_len:]
        
        # Forward pass with reasoning layers enabled
        logits = model.forward(
            tokens,
            force_symbolic=force_symbolic,
            force_causal=force_causal,
        )
        
        # Apply temperature with neuromodulation
        effective_temp = temperature * exploration
        next_logits = logits[:, -1, :] / max(effective_temp, 0.1)
        
        # Repetition penalty
        if repetition_penalty != 1.0:
            for token_id in tokens[0].tolist():
                if next_logits[0, token_id] > 0:
                    next_logits[0, token_id] /= repetition_penalty
                else:
                    next_logits[0, token_id] *= repetition_penalty
        
        # Top-k filtering
        if top_k > 0:
            topk_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < topk_vals[:, -1:]] = float('-inf')
        
        # Top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            
            sorted_mask = cumulative_probs > top_p
            sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
            sorted_mask[..., 0] = False
            
            mask = sorted_mask.scatter(1, sorted_idx, sorted_mask)
            next_logits[mask] = float('-inf')
        
        # Sample
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        if stop_token_id is not None and next_token.item() == stop_token_id:
            break
        
        tokens = torch.cat([tokens, next_token], dim=1)
    
    # Apply Hebbian update if enabled
    if do_hebbian and hasattr(model, 'hebbian_update'):
        model.hebbian_update()
    
    return tokens


def clean_response(response: str) -> str:
    """Clean up the model response."""
    # Remove END_TOKEN and anything after
    if END_TOKEN in response:
        response = response.split(END_TOKEN, 1)[0]
    
    # Stop at newline for single-turn responses
    if "\n" in response:
        response = response.split("\n")[0]
    
    # Clean up User:/Assistant: if model generated them
    if "User:" in response:
        response = response.split("User:")[0]
    
    return response.strip()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Chat with NeuroLLM")
    parser.add_argument("--checkpoint", default="neuro_finetuned.pt", help="Model checkpoint")
    parser.add_argument("--max_tokens", type=int, default=64, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--tokenizer", choices=["bpe", "char"], default="bpe",
                        help="Tokenizer type: bpe (GPT-2 BPE, default) or char (character-level)")
    parser.add_argument("--mode", choices=["chat", "question", "raw"], default="chat",
                        help="Prompt format: chat (User/Assistant), question (Q/A), raw (no format)")
    
    # Reasoning options
    parser.add_argument("--reasoning", action="store_true", default=True,
                        help="Enable reasoning layers (symbolic + causal)")
    parser.add_argument("--no-reasoning", dest="reasoning", action="store_false",
                        help="Disable reasoning layers")
    parser.add_argument("--symbolic", action="store_true",
                        help="Force symbolic reasoning layer only")
    parser.add_argument("--causal", action="store_true",
                        help="Force causal inference layer only")
    parser.add_argument("--no-hebbian", dest="hebbian", action="store_false", default=True,
                        help="Disable Hebbian learning during chat")
    
    # Sampling options
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p (nucleus) sampling")
    parser.add_argument("--repetition_penalty", type=float, default=1.2, help="Repetition penalty")
    
    args = parser.parse_args()
    
    device = setup_device()
    
    # Select tokenizer
    if args.tokenizer == "bpe":
        if not HAS_TIKTOKEN:
            print("ERROR: tiktoken required for BPE tokenizer. Run: pip install tiktoken")
            print("Falling back to character tokenizer...")
            tokenizer = CharTokenizer()
        else:
            tokenizer = BPETokenizer()
            print(f"Using BPE tokenizer (vocab={tokenizer.vocab_size:,})")
    else:
        tokenizer = CharTokenizer()
        print(f"Using character tokenizer (vocab={tokenizer.vocab_size})")
    
    # Load model
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        print(f"Loading model from {args.checkpoint}...")
        model = NeuroLLM.load(args.checkpoint, device)
    else:
        print(f"Checkpoint not found: {args.checkpoint}")
        return
    
    model = model.to(device)
    model.eval()
    
    # Determine reasoning configuration
    force_symbolic = args.reasoning or args.symbolic
    force_causal = args.reasoning or args.causal
    
    params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*60}")
    print(f"  NeuroLLM Chat")
    print(f"{'='*60}")
    print(f"Parameters: {params:,}")
    print(f"Device: {device}")
    print(f"Temperature: {args.temperature}")
    print(f"Prompt mode: {args.mode}")
    print(f"Reasoning: symbolic={force_symbolic}, causal={force_causal}")
    print(f"Hebbian learning: {args.hebbian}")
    print(f"\nCommands:")
    print(f"  'quit'       - Exit chat")
    print(f"  'stats'      - Show model stats")
    print(f"  'clear'      - Clear conversation memory")
    print(f"  'mode chat/question/raw' - Switch prompt format")
    print(f"  'reasoning on/off' - Toggle reasoning layers")
    print(f"  'hebbian on/off'   - Toggle Hebbian learning")
    print(f"{'='*60}\n")
    
    use_reasoning = args.reasoning
    use_hebbian = args.hebbian
    prompt_mode = args.mode
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("Goodbye!")
                break
            
            if user_input.lower() == 'stats':
                stats = model.get_stats()
                print(f"\n  Model Stats:")
                print(f"  - Hebbian updates: {stats.get('hebbian_updates', 0)}")
                print(f"  - Corrections: {stats.get('corrections', 0)}")
                print(f"  - Working memory: {stats.get('working_memory', 'N/A')}")
                if hasattr(model, 'neuromod'):
                    print(f"  - Dopamine: {model.neuromod.dopamine:.3f}")
                    print(f"  - Exploration: {model.neuromod.get_exploration_rate():.3f}")
                print()
                continue
            
            if user_input.lower() == 'clear':
                if hasattr(model, 'clear_conversation'):
                    model.clear_conversation()
                print("  [Conversation cleared]\n")
                continue
            
            if user_input.lower() == 'reasoning on':
                use_reasoning = True
                print("  [Reasoning layers ENABLED]\n")
                continue
            
            if user_input.lower() == 'reasoning off':
                use_reasoning = False
                print("  [Reasoning layers DISABLED]\n")
                continue
            
            if user_input.lower() == 'hebbian on':
                use_hebbian = True
                print("  [Hebbian learning ENABLED]\n")
                continue
            
            if user_input.lower() == 'hebbian off':
                use_hebbian = False
                print("  [Hebbian learning DISABLED]\n")
                continue
            
            if user_input.lower().startswith('mode '):
                new_mode = user_input.split(' ', 1)[1].lower().strip()
                if new_mode in ['chat', 'question', 'raw']:
                    prompt_mode = new_mode
                    print(f"  [Prompt mode: {prompt_mode}]\n")
                else:
                    print(f"  [Unknown mode. Use: chat, question, raw]\n")
                continue
            
            # Format the prompt to match training data
            formatted_prompt = format_prompt(user_input, prompt_mode)
            
            # Encode and generate
            tokens = tokenizer.encode(formatted_prompt)
            input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
            
            with torch.no_grad():
                output = generate_with_reasoning(
                    model,
                    input_ids,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    repetition_penalty=args.repetition_penalty,
                    force_symbolic=use_reasoning,
                    force_causal=use_reasoning,
                    do_hebbian=use_hebbian,
                    stop_token_id=tokenizer.eos_id,
                )
            
            response = tokenizer.decode(output[0][len(tokens):])
            response = clean_response(response)
            print(f"AI: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            import traceback
            print(f"Error: {e}")
            traceback.print_exc()
            print()


if __name__ == "__main__":
    main()
