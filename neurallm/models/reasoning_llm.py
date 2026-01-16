"""
ReasoningLLM: Language model with integrated brain-like reasoning.

Key features:
1. Shared WorkingMemory across all layers
2. SymbolicReasoningLayer for multi-step logic
3. CausalInferenceLayer for cause-effect understanding
4. ReasoningProbes for verification

This model extends DendriticLLM with actual reasoning capabilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple
import math

from neurallm.layers.dendritic_attention import DendriticAttention
from neurallm.layers.biological_mlp import BiologicalDendriticMLP
from neurallm.brain.working_memory import WorkingMemory
from neurallm.layers.symbolic_layer import SymbolicReasoningLayer
from neurallm.layers.causal_layer import CausalInferenceLayer


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor] = None,
        start_pos: int = 0,
    ) -> Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).type_as(x) * self.weight


class ReasoningTransformerBlock(nn.Module):
    """
    Transformer block with integrated reasoning capabilities.
    
    Architecture:
    1. Read from shared memory
    2. Attention + MLP (standard transformer)
    3. Symbolic reasoning (optional, for later layers)
    4. Causal inference (optional, for later layers)
    5. Write important info back to memory
    
    Args:
        dim: Model dimension
        num_heads: Number of attention heads
        memory: Shared WorkingMemory instance
        use_symbolic: Whether to use symbolic reasoning
        use_causal: Whether to use causal inference
        layer_idx: Layer index for reasoning trace
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        memory: Optional[WorkingMemory] = None,
        use_symbolic: bool = False,
        use_causal: bool = False,
        dropout: float = 0.0,
        layer_idx: int = 0,
    ):
        super().__init__()
        
        self.dim = dim
        self.layer_idx = layer_idx
        self.use_symbolic = use_symbolic
        self.use_causal = use_causal
        
        # Standard transformer components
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
        
        # Shared memory (passed from parent)
        self.memory = memory
        
        # Memory integration gate
        if memory is not None:
            self.memory_gate = nn.Linear(dim * 2, dim)
        
        # Symbolic reasoning (optional)
        if use_symbolic:
            self.symbolic_norm = RMSNorm(dim)
            self.symbolic = SymbolicReasoningLayer(
                dim=dim,
                num_rules=32,  # Fewer rules for efficiency
                max_chain_length=2,  # 2-hop reasoning
            )
            self.symbolic_gate = nn.Linear(dim * 2, dim)
        
        # Causal inference (optional)
        if use_causal:
            self.causal_norm = RMSNorm(dim)
            self.causal = CausalInferenceLayer(
                dim=dim,
                num_variables=16,  # Smaller for efficiency
            )
            self.causal_gate = nn.Linear(dim * 2, dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # Reasoning trace (for verification)
        self.last_reasoning_trace = {}
    
    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor] = None,
        start_pos: int = 0,
    ) -> Tensor:
        """
        Forward pass with reasoning.
        
        Args:
            x: Input tensor (batch, seq, dim)
            
        Returns:
            Output tensor (batch, seq, dim)
        """
        batch, seq, dim = x.shape
        self.last_reasoning_trace = {"layer": self.layer_idx}
        
        # ========== MEMORY READ ==========
        if self.memory is not None:
            # Read context from memory using sequence mean as query
            query = x.mean(dim=1)  # (batch, dim)
            memory_context = self.memory.read(query)  # (batch, dim)
            
            # Gate: how much to use memory
            gate_input = torch.cat([query, memory_context], dim=-1)
            gate = torch.sigmoid(self.memory_gate(gate_input))
            
            # Add memory context to sequence (broadcast across seq)
            memory_contribution = (gate * memory_context).unsqueeze(1)
            x = x + 0.1 * memory_contribution  # Small contribution
            
            self.last_reasoning_trace["memory_read"] = True
        
        # ========== ATTENTION ==========
        h = self.attn_norm(x)
        x = x + self.dropout(self.attn(
            h,
            freqs_cis=freqs_cis,
            start_pos=start_pos,
        ))
        
        # ========== MLP ==========
        h = self.mlp_norm(x)
        x = x + self.dropout(self.mlp(h))
        
        # ========== SYMBOLIC REASONING ==========
        if self.use_symbolic:
            h = self.symbolic_norm(x)
            # Symbolic layer expects 2D, flatten
            h_flat = h.view(-1, dim)
            symbolic_out = self.symbolic(h_flat)
            symbolic_out = symbolic_out.view(batch, seq, dim)
            
            # Gate symbolic contribution
            gate_input = torch.cat([x, symbolic_out], dim=-1)
            gate = torch.sigmoid(self.symbolic_gate(gate_input))
            x = x + gate * symbolic_out
            
            self.last_reasoning_trace["symbolic"] = True
        
        # ========== CAUSAL INFERENCE ==========
        if self.use_causal:
            h = self.causal_norm(x)
            causal_out = self.causal(h)
            
            # Gate causal contribution
            gate_input = torch.cat([x, causal_out], dim=-1)
            gate = torch.sigmoid(self.causal_gate(gate_input))
            x = x + gate * causal_out
            
            self.last_reasoning_trace["causal"] = True
        
        # ========== MEMORY WRITE ==========
        if self.memory is not None:
            # Write sequence summary to memory
            summary = x.mean(dim=1)  # (batch, dim)
            self.memory.write(summary, summary, strength=0.5)
            
            self.last_reasoning_trace["memory_write"] = True
        
        return x
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        stats = {
            "layer_idx": self.layer_idx,
            "use_symbolic": self.use_symbolic,
            "use_causal": self.use_causal,
        }
        if hasattr(self.mlp, 'get_stats'):
            stats["mlp"] = self.mlp.get_stats()
        return stats


class ReasoningLLM(nn.Module):
    """
    Language Model with integrated reasoning capabilities.
    
    Extends DendriticLLM with:
    - Shared WorkingMemory across all layers
    - SymbolicReasoningLayer in later layers
    - CausalInferenceLayer in later layers
    - ReasoningProbes for verification
    
    Args:
        vocab_size: Vocabulary size
        dim: Model dimension
        num_layers: Number of transformer blocks
        num_heads: Attention heads
        max_seq_len: Maximum sequence length
        memory_slots: Number of working memory slots
        reasoning_layers: Which fraction of layers use reasoning (default: later half)
        
    Example:
        >>> model = ReasoningLLM(vocab_size=32000, dim=512, num_layers=6)
        >>> tokens = torch.randint(0, 32000, (4, 128))
        >>> logits = model(tokens)
        >>> # Check reasoning trace
        >>> print(model.get_reasoning_trace())
    """
    
    def __init__(
        self,
        vocab_size: int,
        dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 2048,
        memory_slots: int = 64,
        dropout: float = 0.0,
        tie_weights: bool = True,
        reasoning_start_layer: Optional[int] = None,  # When to start reasoning
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        
        # When to start using reasoning modules (default: later half)
        if reasoning_start_layer is None:
            reasoning_start_layer = num_layers // 2
        self.reasoning_start_layer = reasoning_start_layer
        
        # Token embedding
        self.tok_embedding = nn.Embedding(vocab_size, dim)
        
        # Rotary positional embeddings
        self.register_buffer(
            "freqs_cis",
            self._precompute_freqs_cis(dim // num_heads, max_seq_len * 2)
        )
        
        # ========== SHARED WORKING MEMORY ==========
        self.memory = WorkingMemory(
            dim=dim,
            num_slots=memory_slots,
            num_heads=4,
            decay_rate=0.9,
        )
        
        # ========== REASONING TRANSFORMER BLOCKS ==========
        self.layers = nn.ModuleList([
            ReasoningTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                memory=self.memory,  # Shared across all layers!
                use_symbolic=(i >= reasoning_start_layer),
                use_causal=(i >= reasoning_start_layer),
                dropout=dropout,
                layer_idx=i,
            )
            for i in range(num_layers)
        ])
        
        # Final norm and output
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        
        # Tie weights
        if tie_weights:
            self.output.weight = self.tok_embedding.weight
        
        # Initialize
        self._init_weights()
        
        # Reasoning statistics
        self.reasoning_trace = []
    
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
        start_pos: int = 0,
        return_reasoning_trace: bool = False,
    ) -> Tensor:
        """
        Forward pass with reasoning.
        
        Args:
            tokens: Token IDs of shape (batch, seq_len)
            start_pos: Starting position (for caching)
            return_reasoning_trace: If True, store reasoning trace
            
        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = tokens.shape
        
        # Clear memory at start of sequence (optional)
        # self.memory.clear()
        
        # Embedding
        h = self.tok_embedding(tokens)
        
        # Collect reasoning trace
        if return_reasoning_trace:
            self.reasoning_trace = []
        
        # Apply reasoning transformer layers
        for layer in self.layers:
            h = layer(h, freqs_cis=self.freqs_cis, start_pos=start_pos)
            
            if return_reasoning_trace:
                self.reasoning_trace.append(layer.last_reasoning_trace.copy())
        
        # Final norm and output
        h = self.norm(h)
        logits = self.output(h)
        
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
    
    def get_reasoning_trace(self) -> List[Dict]:
        """Get the reasoning trace from the last forward pass."""
        return self.reasoning_trace
    
    def get_memory_stats(self) -> Dict:
        """Get working memory statistics."""
        return self.memory.get_stats()
    
    def clear_memory(self):
        """Clear working memory."""
        self.memory.clear()

    def reset_state(self):
        """Reset stateful modules to avoid cross-batch leakage."""
        self.clear_memory()
    
    def get_architecture_stats(self) -> Dict:
        """Get model architecture statistics."""
        stats = {
            "num_layers": self.num_layers,
            "dim": self.dim,
            "reasoning_start_layer": self.reasoning_start_layer,
            "memory_slots": self.memory.num_slots,
            "layers": [],
        }
        
        for layer in self.layers:
            stats["layers"].append(layer.get_stats())
        
        return stats
    
    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        stop_token_id: Optional[int] = None,
    ) -> Tensor:
        """Generate text autoregressively."""
        self.eval()
        self.clear_memory()  # Start fresh
        
        tokens = prompt_tokens.clone()
        
        for _ in range(max_new_tokens):
            if tokens.shape[1] >= self.max_seq_len:
                tokens = tokens[:, -self.max_seq_len:]
            
            logits = self.forward(tokens)
            next_logits = logits[:, -1, :] / temperature
            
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


class ReasoningProbe(nn.Module):
    """
    Probe to verify that the model is actually reasoning.
    
    Analyzes hidden states to detect:
    1. Number of reasoning steps taken
    2. Consistency between consecutive states
    3. Memory utilization
    
    Use this during evaluation to verify reasoning behavior.
    """
    
    def __init__(self, dim: int, max_steps: int = 10):
        super().__init__()
        self.dim = dim
        self.max_steps = max_steps
        
        # Detect number of reasoning steps
        self.step_detector = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, max_steps),
        )
        
        # Check consistency between states
        self.consistency_check = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
        )
        
        # Detect reasoning type
        self.reasoning_type = nn.Linear(dim, 4)  # none, symbolic, causal, both
    
    def forward(
        self,
        hidden_states: Tensor,  # (batch, seq, dim)
        layer_outputs: Optional[List[Tensor]] = None,
    ) -> Dict:
        """
        Analyze hidden states for reasoning patterns.
        
        Returns:
            Dict with reasoning metrics
        """
        batch, seq, dim = hidden_states.shape
        
        # Pool across sequence
        pooled = hidden_states.mean(dim=1)  # (batch, dim)
        
        # Detect reasoning steps
        step_logits = self.step_detector(pooled)
        predicted_steps = step_logits.argmax(dim=-1)
        
        # Detect reasoning type
        type_logits = self.reasoning_type(pooled)
        predicted_type = type_logits.argmax(dim=-1)
        type_names = ["none", "symbolic", "causal", "both"]
        
        # Check consistency if we have layer outputs
        consistency_score = 1.0
        if layer_outputs is not None and len(layer_outputs) > 1:
            consistencies = []
            for i in range(len(layer_outputs) - 1):
                prev = layer_outputs[i].mean(dim=1)
                curr = layer_outputs[i + 1].mean(dim=1)
                check_input = torch.cat([prev, curr], dim=-1)
                score = self.consistency_check(check_input).sigmoid()
                consistencies.append(score)
            consistency_score = torch.stack(consistencies).mean().item()
        
        return {
            "predicted_steps": predicted_steps,
            "step_distribution": F.softmax(step_logits, dim=-1),
            "reasoning_type": [type_names[t.item()] for t in predicted_type],
            "consistency_score": consistency_score,
        }
