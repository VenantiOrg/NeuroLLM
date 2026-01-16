from __future__ import annotations

"""
BrainLLM: Complete brain-inspired language model.

Integrates ALL brain mechanisms:
1. Neuromodulation (dopamine, serotonin, norepinephrine)
2. Predictive Coding (error-based processing)
3. Recurrent Reasoning (pondering)
4. Episodic Memory (long-term storage)
5. Working Memory (short-term)
6. Symbolic Reasoning
7. Causal Inference

This is the most biologically-complete model in NeuroLLM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple
import math

from neurallm.layers.dendritic_attention import DendriticAttention
from neurallm.layers.biological_mlp import BiologicalDendriticMLP
from neurallm.layers.predictive_layer import PredictiveCodingLayer
from neurallm.layers.symbolic_layer import SymbolicReasoningLayer
from neurallm.layers.causal_layer import CausalInferenceLayer
from neurallm.brain.working_memory import WorkingMemory
from neurallm.brain.episodic_memory import EpisodicMemory
from neurallm.brain.neuromodulation import NeuromodulationSystem


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).type_as(x) * self.weight


class RecurrentReasoningBlock(nn.Module):
    """
    Transformer block with recurrent reasoning (pondering).
    
    The brain doesn't just process once - it iterates until confident.
    This block can run multiple times on the same input.
    
    Args:
        dim: Hidden dimension
        num_heads: Attention heads
        max_iterations: Maximum pondering steps
        confidence_threshold: Stop early if confident
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        max_iterations: int = 3,
        confidence_threshold: float = 0.9,
        dropout: float = 0.0,
        use_predictive: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.max_iterations = max_iterations
        self.confidence_threshold = confidence_threshold
        self.use_predictive = use_predictive
        
        # Core components
        self.attn_norm = RMSNorm(dim)
        self.attn = DendriticAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            causal=True,
        )
        
        self.mlp_norm = RMSNorm(dim)
        self.mlp = BiologicalDendriticMLP(
            dim=dim,
            num_branches=16,
            hidden_per_branch=64,
        )
        
        # Predictive coding (optional)
        if use_predictive:
            self.predictive = PredictiveCodingLayer(dim=dim)
        
        # Confidence estimator
        self.confidence_head = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid(),
        )
        
        # Halting probability (for adaptive compute time)
        self.halt_head = nn.Linear(dim, 1)
        
        self.dropout = nn.Dropout(dropout)
        
        # Track pondering statistics
        self.last_num_iterations = 0
        self.last_confidence = 0.0
    
    def single_step(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor] = None,
        start_pos: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        """Single reasoning step."""
        # Attention
        h = self.attn_norm(x)
        x = x + self.dropout(self.attn(
            h,
            freqs_cis=freqs_cis,
            start_pos=start_pos,
        ))
        
        # MLP
        h = self.mlp_norm(x)
        x = x + self.dropout(self.mlp(h))
        
        # Confidence
        confidence = self.confidence_head(x.mean(dim=1))  # (batch, 1)
        
        return x, confidence
    
    def forward(
        self,
        x: Tensor,
        force_iterations: Optional[int] = None,
        freqs_cis: Optional[Tensor] = None,
        start_pos: int = 0,
    ) -> Tensor:
        """
        Forward with adaptive pondering.
        
        Args:
            x: Input tensor (batch, seq, dim)
            force_iterations: Override adaptive compute
            
        Returns:
            Output after pondering
        """
        batch_size = x.shape[0]
        
        # Predictive coding first
        if self.use_predictive:
            x = self.predictive(x)
        
        # Adaptive compute time
        num_iterations = force_iterations or self.max_iterations
        
        # Simple pondering: just iterate (for now, skip complex accumulation)
        confidence = torch.zeros(batch_size, 1, device=x.device)
        
        for t in range(num_iterations):
            x, confidence = self.single_step(x, freqs_cis=freqs_cis, start_pos=start_pos)
            
            # Early exit if confident (during inference)
            if not self.training and confidence.mean() > self.confidence_threshold:
                self.last_num_iterations = t + 1
                self.last_confidence = confidence.mean().item()
                return x
        
        self.last_num_iterations = num_iterations
        self.last_confidence = confidence.mean().item()
        
        return x
    
    def reset(self):
        """Reset predictive state."""
        if self.use_predictive:
            self.predictive.reset()


class BrainLLM(nn.Module):
    """
    Complete brain-inspired language model.
    
    Integrates:
    - Neuromodulation (adapts learning rate)
    - Predictive Coding (efficient processing)
    - Recurrent Reasoning (pondering)
    - Working Memory (short-term)
    - Episodic Memory (long-term)
    - Symbolic Reasoning (rules)
    - Causal Inference (cause-effect)
    
    Args:
        vocab_size: Vocabulary size
        dim: Hidden dimension
        num_layers: Number of layers
        num_heads: Attention heads
        max_seq_len: Maximum sequence length
    """
    
    def __init__(
        self,
        vocab_size: int,
        dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 2048,
        memory_slots: int = 64,
        episodic_memory_size: int = 1000,
        max_pondering_steps: int = 3,
        dropout: float = 0.0,
        tie_weights: bool = True,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        
        # Token embedding
        self.tok_embedding = nn.Embedding(vocab_size, dim)
        
        # Rotary positional embeddings
        self.register_buffer(
            "freqs_cis",
            self._precompute_freqs_cis(dim // num_heads, max_seq_len * 2)
        )
        
        # ========== BRAIN SYSTEMS ==========
        
        # 1. Neuromodulation (global)
        self.neuromod = NeuromodulationSystem(
            dim=dim,
            baseline_lr=1e-4,
        )
        
        # 2. Working Memory (shared)
        self.working_memory = WorkingMemory(
            dim=dim,
            num_slots=memory_slots,
        )
        
        # 3. Episodic Memory (long-term)
        self.episodic_memory = EpisodicMemory(
            dim=dim,
            max_episodes=episodic_memory_size,
        )
        
        # 4. Symbolic Reasoning (for later layers)
        self.symbolic = SymbolicReasoningLayer(
            dim=dim,
            num_rules=32,
            max_chain_length=2,
        )
        
        # 5. Causal Inference (for later layers)
        self.causal = CausalInferenceLayer(
            dim=dim,
            num_variables=16,
        )
        
        # ========== LAYERS ==========
        
        # Early layers: pattern recognition (predictive coding)
        self.early_layers = nn.ModuleList([
            RecurrentReasoningBlock(
                dim=dim,
                num_heads=num_heads,
                max_iterations=1,  # No pondering early
                use_predictive=True,
                dropout=dropout,
            )
            for _ in range(num_layers // 2)
        ])
        
        # Late layers: reasoning (pondering enabled)
        self.late_layers = nn.ModuleList([
            RecurrentReasoningBlock(
                dim=dim,
                num_heads=num_heads,
                max_iterations=max_pondering_steps,
                use_predictive=False,  # Already filtered
                dropout=dropout,
            )
            for _ in range(num_layers - num_layers // 2)
        ])
        
        # Memory integration gates
        self.working_memory_gate = nn.Linear(dim * 2, dim)
        self.episodic_memory_gate = nn.Linear(dim * 2, dim)
        self.symbolic_gate = nn.Linear(dim * 2, dim)
        self.causal_gate = nn.Linear(dim * 2, dim)
        
        # Final norm and output
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        
        # Tie weights
        if tie_weights:
            self.output.weight = self.tok_embedding.weight
        
        # Initialize
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.tok_embedding.weight, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def _precompute_freqs_cis(self, dim: int, max_len: int, theta: float = 10000.0):
        """Precompute rotary embedding frequencies."""
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_len)
        freqs = torch.outer(t, freqs)
        return torch.polar(torch.ones_like(freqs), freqs)
    
    def forward(
        self,
        tokens: Tensor,
        return_brain_state: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict]:
        """
        Forward pass with full brain processing.
        
        Args:
            tokens: Token IDs (batch, seq_len)
            return_brain_state: If True, return brain state info
            
        Returns:
            Logits, optionally with brain state
        """
        batch_size, seq_len = tokens.shape
        
        # Embedding
        h = self.tok_embedding(tokens)
        
        brain_state = {}
        
        # ========== EARLY LAYERS (Pattern Recognition) ==========
        for layer in self.early_layers:
            h = layer(h, freqs_cis=self.freqs_cis, start_pos=0)
        
        # ========== MEMORY RETRIEVAL ==========
        
        # Working memory: what did we just see?
        query = h.mean(dim=1)  # (batch, dim)
        wm_context = self.working_memory.read(query)
        wm_gate = torch.sigmoid(self.working_memory_gate(
            torch.cat([query, wm_context], dim=-1)
        ))
        h = h + 0.1 * (wm_gate * wm_context).unsqueeze(1)
        
        # Episodic memory: have we seen this before?
        em_context = self.episodic_memory.recall(query)
        em_gate = torch.sigmoid(self.episodic_memory_gate(
            torch.cat([query, em_context], dim=-1)
        ))
        h = h + 0.1 * (em_gate * em_context).unsqueeze(1)
        
        # ========== LATE LAYERS (Reasoning with Pondering) ==========
        total_pondering = 0
        for layer in self.late_layers:
            h = layer(h, freqs_cis=self.freqs_cis, start_pos=0)
            total_pondering += layer.last_num_iterations
        
        # ========== SYMBOLIC REASONING ==========
        h_flat = h.view(-1, self.dim)
        symbolic_out = self.symbolic(h_flat).view(batch_size, seq_len, -1)
        sym_gate = torch.sigmoid(self.symbolic_gate(
            torch.cat([h, symbolic_out], dim=-1)
        ))
        h = h + sym_gate * symbolic_out
        
        # ========== CAUSAL INFERENCE ==========
        causal_out = self.causal(h)
        causal_gate = torch.sigmoid(self.causal_gate(
            torch.cat([h, causal_out], dim=-1)
        ))
        h = h + causal_gate * causal_out
        
        # ========== MEMORY WRITE ==========
        # Store in working memory
        summary = h.mean(dim=1)
        self.working_memory.write(summary, summary, strength=0.5)
        
        # Final output
        h = self.norm(h)
        logits = self.output(h)
        
        if return_brain_state:
            brain_state = {
                'total_pondering_steps': total_pondering,
                'neuromod': self.neuromod.get_stats(),
                'working_memory': self.working_memory.get_stats(),
                'episodic_memory': self.episodic_memory.get_stats(),
            }
            return logits, brain_state
        
        return logits
    
    def forward_loss(
        self,
        tokens: Tensor,
        labels: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Forward with loss computation."""
        if labels is None:
            labels = tokens[:, 1:]
            tokens = tokens[:, :-1]
        
        logits = self.forward(tokens)
        
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
        )
        
        return loss, logits
    
    def update_neuromodulation(
        self,
        loss: float,
        reward: float = 0.0,
        hidden_state: Optional[Tensor] = None,
    ):
        """Update neuromodulation based on learning signal."""
        return self.neuromod.update(loss, reward, hidden_state=hidden_state)
    
    def store_episode(
        self,
        context: Tensor,
        response: Tensor,
        reward: float = 1.0,
    ):
        """Store successful reasoning in episodic memory."""
        self.episodic_memory.store(context, response, reward)
    
    def consolidate_memories(self):
        """Run memory consolidation (call periodically)."""
        self.episodic_memory.consolidate()
    
    def clear_memories(self):
        """Clear all memories."""
        self.working_memory.clear()
        self.episodic_memory.clear()
    
    def reset_layers(self):
        """Reset all predictive states."""
        for layer in self.early_layers:
            layer.reset()
        for layer in self.late_layers:
            layer.reset()

    def reset_state(self, reset_episodic: bool = False):
        """Reset stateful modules to avoid cross-batch leakage."""
        if self.working_memory is not None:
            self.working_memory.clear()
        if reset_episodic and self.episodic_memory is not None:
            self.episodic_memory.clear()
        self.reset_layers()
    
    def get_brain_stats(self) -> Dict:
        """Get comprehensive brain statistics."""
        return {
            'neuromodulation': self.neuromod.get_stats(),
            'working_memory': self.working_memory.get_stats(),
            'episodic_memory': self.episodic_memory.get_stats(),
            'num_layers': self.num_layers,
            'dim': self.dim,
        }
    
    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        stop_token_id: Optional[int] = None,
        use_episodic: bool = True,
    ) -> Tensor:
        """Generate with brain-modulated sampling."""
        self.eval()
        self.clear_memories()
        
        tokens = prompt_tokens.clone()
        
        for _ in range(max_new_tokens):
            if tokens.shape[1] >= self.max_seq_len:
                tokens = tokens[:, -self.max_seq_len:]
            
            logits = self.forward(tokens)
            
            # Apply neuromodulation to temperature
            exploration_temp = self.neuromod.get_exploration_rate()
            effective_temp = temperature * exploration_temp
            
            next_logits = logits[:, -1, :] / effective_temp
            
            # Top-k filtering
            if top_k > 0:
                indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            if stop_token_id is not None and next_token.item() == stop_token_id:
                break
            
            tokens = torch.cat([tokens, next_token], dim=1)
        
        return tokens
