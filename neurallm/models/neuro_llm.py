from __future__ import annotations

"""
NeuroLLM: The Complete Brain-Inspired Language Model.

This is THE unified model combining ALL brain mechanisms:

1. ARCHITECTURE:
   - Dendritic attention (sparse, adaptive)
   - Biological MLP (branching, self-selecting)
   - Predictive coding (error-based processing)
   - Recurrent reasoning (pondering)

2. MEMORY:
   - Working memory (short-term, within conversation)
   - Episodic memory (long-term, across conversations)

3. REASONING:
   - Symbolic reasoning (rules, logic chains)
   - Causal inference (cause-effect)

4. LEARNING:
   - Hebbian updates (fire together, wire together)
   - Gradient updates on corrections
   - Neuromodulation (dopamine adjusts learning rate)

5. SELF-IMPROVEMENT:
   - Learns during chat
   - Stores successful reasoning
   - Consolidates memories

Usage:
    model = NeuroLLM.create(vocab_size=32000)
    
    # Chat mode (learns while chatting)
    response = model.chat("What is 2+2?")
    
    # If user corrects, model learns
    model.chat("No, that's wrong")  # Triggers correction update
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple, Union
import math

from neurallm.layers.dendritic_attention import DendriticAttention
from neurallm.layers.biological_mlp import BiologicalDendriticMLP
from neurallm.layers.predictive_layer import PredictiveCodingLayer
from neurallm.layers.symbolic_layer import SymbolicReasoningLayer
from neurallm.layers.causal_layer import CausalInferenceLayer
from neurallm.layers.delta_residual import AdaptiveDeltaResidual
from neurallm.layers.parallel_verifier import ParallelVerificationLayer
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


class NeuroBlock(nn.Module):
    """
    Single transformer block with ALL brain mechanisms.
    
    Each block has:
    - Predictive coding (optional)
    - Dendritic attention
    - Biological MLP
    - Symbolic reasoning (optional, late layers)
    - Causal inference (optional, late layers)
    - Memory access
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        memory: Optional[WorkingMemory] = None,
        use_predictive: bool = False,
        use_symbolic: bool = False,
        use_causal: bool = False,
        max_pondering: int = 1,
        dropout: float = 0.0,
        use_biological_mlp: bool = True,  # Toggle between biological/standard MLP
        use_standard_attention: bool = False,  # Toggle between dendritic/standard attention
        cross_branch_gating: bool = True,  # Enable GLU-style gating between branches
        use_delta_residual: bool = False,  # Use DDL instead of additive residuals
        use_parallel_verifier: bool = False,  # Use parallel verification loops
    ):
        super().__init__()
        self.dim = dim
        self.use_predictive = use_predictive
        self.use_symbolic = use_symbolic
        self.use_causal = use_causal
        self.max_pondering = max_pondering
        self.memory = memory
        self.use_standard_attention = use_standard_attention
        self.use_delta_residual = use_delta_residual
        self.use_parallel_verifier = use_parallel_verifier
        
        # Core components
        self.attn_norm = RMSNorm(dim)
        
        if use_standard_attention:
            # Standard PyTorch Multi-head Attention for debugging
            self.attn = nn.MultiheadAttention(
                embed_dim=dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
        else:
            self.attn = DendriticAttention(
                embed_dim=dim,
                num_heads=num_heads,
                dropout=dropout,
                causal=True,
            )
        
        self.mlp_norm = RMSNorm(dim)
        
        if use_biological_mlp:
            # Dynamic MLP sizing based on dim
            num_branches = max(4, dim // 32)
            while dim % num_branches != 0 and num_branches > 1:
                num_branches -= 1
            input_per_branch = dim // num_branches
            hidden_per_branch = input_per_branch * 4
            
            self.mlp = BiologicalDendriticMLP(
                dim=dim,
                num_branches=num_branches,
                hidden_per_branch=hidden_per_branch,
                cross_branch_gating=cross_branch_gating,
            )
        else:
            # Standard MLP for tasks where biological structure causes issues
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 4),
                nn.SiLU(),
                nn.Linear(dim * 4, dim),
            )
        
        # ===== BRAIN LAYERS WITH ADAPTIVE REASONING =====
        # Gates start at 50% (sigmoid(0)=0.5) to allow reasoning during training.
        
        # Predictive coding (early layers)
        if use_predictive:
            self.predictive = PredictiveCodingLayer(dim=self.dim)
            self.predictive_complexity_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.predictive_complexity_gate.weight)
            nn.init.zeros_(self.predictive_complexity_gate.bias)
        
        # Symbolic reasoning (late layers)
        if use_symbolic:
            self.symbolic = SymbolicReasoningLayer(
                dim=self.dim,
                num_rules=32,
                max_chain_length=2,
            )
            self.symbolic_gate = nn.Linear(self.dim * 2, self.dim)
            self.symbolic_complexity_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.symbolic_complexity_gate.weight)
            nn.init.zeros_(self.symbolic_complexity_gate.bias)
        
        # Causal inference (late layers)
        if use_causal:
            self.causal = CausalInferenceLayer(dim=self.dim, num_variables=16)
            self.causal_gate = nn.Linear(self.dim * 2, self.dim)
            self.causal_complexity_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.causal_complexity_gate.weight)
            nn.init.zeros_(self.causal_complexity_gate.bias)
        
        # Memory gate
        if memory is not None:
            self.memory_gate = nn.Linear(dim * 2, dim)
        
        # Confidence for pondering
        self.confidence_head = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid(),
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Deep Delta Learning residual connections (optional)
        if use_delta_residual:
            self.attn_ddl = AdaptiveDeltaResidual(dim, init_beta=0.1)
            self.mlp_ddl = AdaptiveDeltaResidual(dim, init_beta=0.1)
        
        # Parallel Verification Loops (optional)
        if use_parallel_verifier:
            self.parallel_verifier = ParallelVerificationLayer(
                dim=dim,
                num_branches=4,
                verification_rounds=2,
                min_survivors=2,
            )
        
        # For tracking
        self.last_activations = None
        self.last_confidence = 0.0
        self.last_symbolic_out = None
        self.last_causal_out = None
        self.last_pred_loss = None
    
    def forward(
        self,
        x: Tensor,
        force_symbolic: bool = False,
        force_causal: bool = False,
    ) -> Tensor:
        batch_size, seq_len = x.shape[:2]
        self.last_symbolic_out = None
        self.last_causal_out = None
        self.last_pred_loss = None
        
        if self.use_predictive:
            # Complexity gate: learn when to engage predictive filtering
            pred_complexity = torch.sigmoid(self.predictive_complexity_gate(x.mean(dim=1)))
            pred_out, pred_info = self.predictive(x, return_prediction=True)
            pred_loss = pred_info["error"].pow(2).mean()
            self.last_pred_loss = pred_loss * pred_complexity.mean()
            # Scale predictive contribution by learned complexity
            x = x * (1 - pred_complexity.unsqueeze(-1) * 0.9) + pred_out * pred_complexity.unsqueeze(-1)
        
        # Memory read (if available AND has actual slots)
        if self.memory is not None and self.memory.num_slots > 0:
            query = x.mean(dim=1)
            mem_context = self.memory.read(query)
            mem_gate = torch.sigmoid(self.memory_gate(
                torch.cat([query, mem_context], dim=-1)
            ))
            x = x + 0.1 * (mem_gate * mem_context).unsqueeze(1)
        
        # Pondering loop
        for _ in range(self.max_pondering):
            # Attention
            h = self.attn_norm(x)
            
            if self.use_standard_attention:
                # Generate causal mask for standard attention
                seq_len = h.size(1)
                causal_mask = torch.triu(
                    torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool),
                    diagonal=1
                )
                attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, is_causal=True)
            else:
                attn_out = self.attn(h)
            
            # Apply residual (DDL or standard additive)
            if self.use_delta_residual:
                x = self.attn_ddl(x, self.dropout(attn_out))
            else:
                x = x + self.dropout(attn_out)
            
            # MLP (store activations for Hebbian)
            h = self.mlp_norm(x)
            mlp_out = self.mlp(h)
            
            # Apply residual (DDL or standard additive)
            if self.use_delta_residual:
                x = self.mlp_ddl(x, self.dropout(mlp_out))
            else:
                x = x + self.dropout(mlp_out)
            self.last_activations = mlp_out.detach()
            
            # Check confidence for early exit
            confidence = self.confidence_head(x.mean(dim=1))
            self.last_confidence = confidence.mean().item()
            
            if not self.training and self.last_confidence > 0.9:
                break
        
        if self.use_symbolic:
            # Complexity gate: learn when to engage symbolic reasoning
            complexity_score = torch.sigmoid(self.symbolic_complexity_gate(x.mean(dim=1)))
            if force_symbolic:
                complexity_score = torch.ones_like(complexity_score)
            h_flat = x.view(-1, self.dim)
            sym_out = self.symbolic(h_flat).view(batch_size, seq_len, -1)
            sym_gate = torch.sigmoid(self.symbolic_gate(
                torch.cat([x, sym_out], dim=-1)
            ))
            # Scale by complexity
            x = x + complexity_score.unsqueeze(-1) * sym_gate * sym_out
            self.last_symbolic_out = sym_out
        
        if self.use_causal:
            # Complexity gate: learn when to engage causal inference
            causal_complexity = torch.sigmoid(self.causal_complexity_gate(x.mean(dim=1)))
            if force_causal:
                causal_complexity = torch.ones_like(causal_complexity)
            causal_out = self.causal(x)
            causal_gate = torch.sigmoid(self.causal_gate(
                torch.cat([x, causal_out], dim=-1)
            ))
            # Scale by complexity
            x = x + causal_complexity.unsqueeze(-1) * causal_gate * causal_out
            self.last_causal_out = causal_out
        
        # Parallel Verification (after reasoning layers)
        if self.use_parallel_verifier:
            x = self.parallel_verifier(x)
        
        # Memory write
        if self.memory is not None:
            summary = x.mean(dim=1)
            self.memory.write(summary, summary, strength=0.5)
        
        return x
    
    def reset(self):
        """Reset predictive state."""
        if self.use_predictive:
            self.predictive.reset()


class NeuroLLM(nn.Module):
    """
    The Complete Brain-Inspired Language Model.
    
    A single unified model with ALL brain mechanisms:
    - Learns during chat (Hebbian + gradient)
    - Remembers (working + episodic memory)
    - Reasons (pondering, symbolic, causal)
    - Adapts (neuromodulation)
    
    Args:
        vocab_size: Vocabulary size
        dim: Hidden dimension
        num_layers: Number of transformer layers
        num_heads: Attention heads per layer
        max_seq_len: Maximum sequence length
        memory_slots: Working memory capacity
        episodic_size: Episodic memory capacity
        max_pondering: Max reasoning iterations per layer
    """
    
    def __init__(
        self,
        vocab_size: int,
        dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 2048,
        memory_slots: int = 64,
        episodic_size: int = 1000,
        max_pondering: int = 2,
        dropout: float = 0.0,
        tie_weights: bool = True,
        use_biological_mlp: bool = True,
        use_standard_attention: bool = False,  # NEW: Toggle standard attention
        calc_max_digits: int = 6,
        calc_vocab_size: int = 11,
        trace_vocab_size: int = 20,
        use_symbolic: bool = True,
        use_causal: bool = True,
        cross_branch_gating: bool = True,  # Enable GLU gating in biological MLP
        use_delta_residual: bool = False,  # Use DDL instead of additive residuals
        use_parallel_verifier: bool = False,  # Use parallel verification loops
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        
        # Token embedding
        self.tok_embedding = nn.Embedding(vocab_size, dim)
        
        # Positional embedding (CRITICAL for language understanding)
        self.pos_embedding = nn.Embedding(max_seq_len, dim)
        
        # ===== BRAIN SYSTEMS =====
        
        # Working memory (shared across layers)
        self.working_memory = WorkingMemory(dim=dim, num_slots=memory_slots)
        
        # Episodic memory (long-term)
        self.episodic_memory = EpisodicMemory(dim=dim, max_episodes=episodic_size)
        
        # Neuromodulation (global learning control)
        self.neuromod = NeuromodulationSystem(dim=dim, baseline_lr=1e-4)
        
        # ===== LAYERS =====
        reasoning_start = num_layers // 2
        
        self.layers = nn.ModuleList([
            NeuroBlock(
                dim=dim,
                num_heads=num_heads,
                memory=self.working_memory,
                # Brain layers with LEARNED ADAPTIVE GATES
                # Gates learn when to engage (low for simple tasks, high for complex)
                use_predictive=(i < reasoning_start),  # Early layers
                use_symbolic=(use_symbolic and i >= reasoning_start),    # Late layers
                use_causal=(use_causal and i >= reasoning_start),      # Late layers
                max_pondering=1 if i < reasoning_start else max_pondering,
                dropout=dropout,
                use_biological_mlp=use_biological_mlp,
                use_standard_attention=use_standard_attention,
                cross_branch_gating=cross_branch_gating,
                use_delta_residual=use_delta_residual,
                use_parallel_verifier=use_parallel_verifier,
            )
            for i in range(num_layers)
        ])
        
        # Episodic memory gate
        self.episodic_gate = nn.Linear(dim * 2, dim)
        
        # Output
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        
        if tie_weights:
            self.output.weight = self.tok_embedding.weight

        # Calculator and trace heads (auxiliary losses for arithmetic)
        self.calc_max_digits = calc_max_digits
        self.calc_vocab_size = calc_vocab_size
        self.trace_vocab_size = trace_vocab_size
        self.calc_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, calc_max_digits * calc_vocab_size),
        )
        self.trace_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, calc_max_digits * trace_vocab_size),
        )
        
        # ===== SELF-LEARNING STATE =====
        self.conversation_history = []
        self.last_response = None
        self.last_prompt = None
        self.total_hebbian_updates = 0
        self.total_corrections = 0
        
        # Initialize
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.tok_embedding.weight, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    @classmethod
    def create(
        cls,
        vocab_size: int = 32000,
        size: str = "small",
        **kwargs,
    ) -> "NeuroLLM":
        """
        Create a NeuroLLM with preset sizes.
        
        Sizes:
        - tiny: 4 layers, 128 dim (~3M params)
        - small: 6 layers, 256 dim (~20M params)
        - medium: 8 layers, 512 dim (~80M params)
        - large: 12 layers, 768 dim (~300M params)
        """
        configs = {
            "tiny": {"dim": 128, "num_layers": 4, "num_heads": 4},
            "small": {"dim": 256, "num_layers": 6, "num_heads": 8},
            "medium": {"dim": 512, "num_layers": 8, "num_heads": 8},
            "large": {"dim": 768, "num_layers": 12, "num_heads": 12},
        }
        
        config = configs.get(size, configs["small"])
        config.update(kwargs)
        
        return cls(vocab_size=vocab_size, **config)
    
    def forward(
        self,
        tokens: Tensor,
        return_hidden: bool = False,
        return_aux: bool = False,
        return_pred_loss: bool = False,
        force_symbolic: bool = False,
        force_causal: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor] | Tuple[Tensor, Dict] | Tuple[Tensor, Tensor, Dict] | Tuple[Tensor, Tensor, Tensor]:
        """
        Forward pass through the model.
        
        Args:
            tokens: Token IDs (batch, seq_len)
            return_hidden: If True, also return hidden states
            return_aux: If True, return auxiliary outputs (calc/trace heads)
            return_pred_loss: If True, return predictive coding loss
            force_symbolic: If True, force symbolic reasoning on
            force_causal: If True, force causal reasoning on
            
        Returns:
            Logits (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = tokens.shape
        
        # Token + positional embedding
        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
        h = self.tok_embedding(tokens) + self.pos_embedding(positions)
        
        pred_loss = None
        pred_loss_count = 0
        if return_pred_loss:
            pred_loss = torch.zeros((), device=tokens.device)

        # Process through layers
        for layer in self.layers:
            h = layer(h, force_symbolic=force_symbolic, force_causal=force_causal)
            if return_pred_loss and layer.last_pred_loss is not None:
                pred_loss = pred_loss + layer.last_pred_loss
                pred_loss_count += 1

        if return_pred_loss and pred_loss_count > 0:
            pred_loss = pred_loss / pred_loss_count
        
        # Episodic memory augmentation (ONLY if enabled)
        if self.episodic_memory.max_episodes > 0:
            query = h.mean(dim=1)
            episodic_context = self.episodic_memory.recall(query)
            ep_gate = torch.sigmoid(self.episodic_gate(
                torch.cat([query, episodic_context], dim=-1)
            ))
            h = h + 0.1 * (ep_gate * episodic_context).unsqueeze(1)
        
        # Output
        h = self.norm(h)
        logits = self.output(h)
        
        aux = None
        if return_aux:
            sym_out = None
            for layer in reversed(self.layers):
                if layer.last_symbolic_out is not None:
                    sym_out = layer.last_symbolic_out
                    break
            if sym_out is None:
                sym_out = h
            sym_pool = sym_out.mean(dim=1)
            calc_logits = self.calc_head(sym_pool).view(
                batch_size, self.calc_max_digits, self.calc_vocab_size
            )
            trace_logits = self.trace_head(sym_pool).view(
                batch_size, self.calc_max_digits, self.trace_vocab_size
            )
            aux = {
                "symbolic_pool": sym_pool,
                "calc_logits": calc_logits,
                "trace_logits": trace_logits,
            }
            if return_pred_loss:
                aux["pred_loss"] = pred_loss

        if return_hidden and return_aux:
            return logits, h, aux
        if return_hidden and return_pred_loss:
            return logits, h, pred_loss
        if return_hidden:
            return logits, h
        if return_aux:
            return logits, aux
        if return_pred_loss:
            return logits, pred_loss
        return logits
    
    def forward_loss(
        self,
        tokens: Tensor,
        labels: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Compute loss."""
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
    
    # ===== SELF-LEARNING METHODS =====
    
    def hebbian_update(self, learning_rate: Optional[float] = None):
        """
        Apply Hebbian learning to active branches.
        
        "Neurons that fire together, wire together"
        """
        if learning_rate is None:
            learning_rate = self.neuromod.get_effective_learning_rate()
        
        with torch.no_grad():
            for layer in self.layers:
                if layer.last_activations is not None:
                    activation_strength = layer.last_activations.abs().mean()
                    # Strengthen active connections in MLP branches
                    for branch in layer.mlp.branches:
                        if hasattr(branch, 'synapses'):
                            # Hebbian: strengthen based on activation magnitude
                            branch.synapses.weight.data += learning_rate * activation_strength * 0.01
        
        self.total_hebbian_updates += 1
    
    def correction_update(
        self,
        prompt_tokens: Tensor,
        correct_tokens: Tensor,
        learning_rate: Optional[float] = None,
    ):
        """
        Learn from a correction (gradient update).
        
        When user corrects the model, do a gradient step.
        """
        if learning_rate is None:
            learning_rate = self.neuromod.get_effective_learning_rate() * 10
        
        # Prepare optimizer for this correction
        optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate)
        
        # Compute loss and update
        loss, _ = self.forward_loss(prompt_tokens, correct_tokens)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        
        # Update neuromodulation (negative surprise)
        self.neuromod.update(loss.item(), reward=0.0)
        
        # Store in episodic memory (negative example)
        with torch.no_grad():
            context = self.tok_embedding(prompt_tokens).mean(dim=(0, 1))
            response = self.tok_embedding(correct_tokens).mean(dim=(0, 1))
            self.episodic_memory.store(context, response, reward=1.0)
        
        self.total_corrections += 1
        
        return loss.item()
    
    def store_successful_response(
        self,
        prompt_tokens: Tensor,
        response_tokens: Tensor,
        reward: float = 1.0,
    ):
        """Store a successful response in episodic memory."""
        with torch.no_grad():
            context = self.tok_embedding(prompt_tokens).mean(dim=(0, 1))
            response = self.tok_embedding(response_tokens).mean(dim=(0, 1))
            self.episodic_memory.store(context, response, reward=reward)
            
            # Update neuromodulation (positive surprise)
            self.neuromod.update(loss=0.5, reward=reward)
    
    def consolidate(self):
        """Run memory consolidation (call periodically)."""
        self.episodic_memory.consolidate()
    
    # ===== MEMORY MANAGEMENT =====
    
    def clear_working_memory(self):
        """Clear working memory (start fresh conversation)."""
        self.working_memory.clear()
    
    def clear_conversation(self):
        """Clear conversation state."""
        self.conversation_history = []
        self.last_response = None
        self.last_prompt = None
        self.clear_working_memory()
        for layer in self.layers:
            layer.reset()

    def reset_predictive_state(self):
        """Reset predictive state across all layers."""
        for layer in self.layers:
            layer.reset()
    
    # ===== GENERATION =====
    
    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        stop_token_id: Optional[int] = None,
        do_hebbian: bool = True,
        greedy: bool = False,
    ) -> Tensor:
        """
        Generate text with optional self-learning.
        
        Args:
            prompt_tokens: Input token IDs
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling (0 to disable)
            top_p: Top-p (nucleus) sampling threshold
            repetition_penalty: Penalty for repeating tokens (1.0 = no penalty)
            stop_token_id: Stop generation at this token
            do_hebbian: Apply Hebbian updates during generation
        """
        self.eval()
        tokens = prompt_tokens.clone()
        
        for _ in range(max_new_tokens):
            if tokens.shape[1] >= self.max_seq_len:
                tokens = tokens[:, -self.max_seq_len:]
            
            logits = self.forward(tokens)
            
            # Neuromodulation-adjusted temperature
            exploration = self.neuromod.get_exploration_rate()
            effective_temp = temperature * exploration
            
            next_logits = logits[:, -1, :] / effective_temp
            
            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in tokens[0].tolist():
                    if next_logits[0, token_id] > 0:
                        next_logits[0, token_id] /= repetition_penalty
                    else:
                        next_logits[0, token_id] *= repetition_penalty
            
            # Top-k filtering
            if top_k > 0:
                topk_vals, topk_idx = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < topk_vals[:, -1:]] = float('-inf')
            
            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                
                # Remove tokens after cumulative prob exceeds top_p
                sorted_mask = cumulative_probs > top_p
                sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                sorted_mask[..., 0] = False
                
                # Scatter mask back
                mask = sorted_mask.scatter(1, sorted_idx, sorted_mask)
                next_logits[mask] = float('-inf')
            
            # Sample
            if greedy:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            
            if stop_token_id is not None and next_token.item() == stop_token_id:
                break
            
            tokens = torch.cat([tokens, next_token], dim=1)
        
        # Apply Hebbian update
        if do_hebbian:
            self.hebbian_update()
        
        return tokens
    
    # ===== STATISTICS =====
    
    # ===== DYNAMIC EVOLUTION =====
    
    def maybe_evolve(self) -> Dict:
        """
        Trigger architecture evolution (growth/pruning).
        
        Call this periodically during training (e.g., every N steps).
        Prunes inactive dendritic branches to improve efficiency.
        
        Returns:
            Evolution statistics
        """
        stats = {
            "layers": [],
            "total_pruned": 0,
            "total_active": 0,
        }
        
        for i, layer in enumerate(self.layers):
            mlp = layer.mlp
            
            # Get activation stats from MLP
            if hasattr(mlp, 'activation_counts'):
                layer_stats = {
                    "layer_idx": i,
                    "total_branches": len(mlp.branches) if hasattr(mlp, 'branches') else 0,
                }
                
                # Count active branches (those that fire frequently)
                if hasattr(mlp, 'branches'):
                    for j, branch in enumerate(mlp.branches):
                        if hasattr(branch, 'total_fires'):
                            if branch.total_fires > 0:
                                layer_stats["total_active"] = layer_stats.get("total_active", 0) + 1
                
                stats["layers"].append(layer_stats)
        
        stats["total_active"] = sum(l.get("total_active", 0) for l in stats["layers"])
        
        # Store in history
        if not hasattr(self, 'evolution_history'):
            self.evolution_history = []
        self.evolution_history.append(stats)
        
        return stats
    
    def get_architecture_stats(self) -> Dict:
        """Get detailed architecture statistics."""
        stats = {
            "num_layers": self.num_layers,
            "dim": self.dim,
            "total_params": sum(p.numel() for p in self.parameters()),
            "layers": [],
        }
        
        for i, layer in enumerate(self.layers):
            layer_stats = {
                "layer_idx": i,
                "use_predictive": layer.use_predictive,
                "use_symbolic": layer.use_symbolic,
                "use_causal": layer.use_causal,
                "max_pondering": layer.max_pondering,
            }
            
            # MLP stats
            if hasattr(layer.mlp, 'branches'):
                layer_stats["num_branches"] = len(layer.mlp.branches)
            
            stats["layers"].append(layer_stats)
        
        return stats
    
    def get_stats(self) -> Dict:
        """Get model statistics."""
        return {
            'parameters': sum(p.numel() for p in self.parameters()),
            'num_layers': self.num_layers,
            'dim': self.dim,
            'hebbian_updates': self.total_hebbian_updates,
            'corrections': self.total_corrections,
            'neuromodulation': self.neuromod.get_stats(),
            'working_memory': self.working_memory.get_stats(),
            'episodic_memory': self.episodic_memory.get_stats(),
        }
    
    def save(self, path: str):
        """Save complete model state."""
        # Get num_heads from first layer
        num_heads = self.layers[0].attn.num_heads if hasattr(self.layers[0].attn, 'num_heads') else 8
        
        torch.save({
            'model_state': self.state_dict(),
            'config': {
                'vocab_size': self.vocab_size,
                'dim': self.dim,
                'num_layers': self.num_layers,
                'num_heads': num_heads,
                'max_seq_len': self.max_seq_len,
                'calc_max_digits': self.calc_max_digits,
                'calc_vocab_size': self.calc_vocab_size,
                'trace_vocab_size': self.trace_vocab_size,
            },
            'stats': {
                'hebbian_updates': self.total_hebbian_updates,
                'corrections': self.total_corrections,
            },
        }, path)
    
    @classmethod
    def load(cls, path: str, device: torch.device = None) -> "NeuroLLM":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        
        config = checkpoint['config']
        # Default num_heads if not in checkpoint
        if 'num_heads' not in config:
            config['num_heads'] = config['dim'] // 32  # Reasonable default
        
        model = cls(**config)
        
        # Load with strict=False to handle minor mismatches
        model.load_state_dict(checkpoint['model_state'], strict=False)
        
        if 'stats' in checkpoint:
            model.total_hebbian_updates = checkpoint['stats'].get('hebbian_updates', 0)
            model.total_corrections = checkpoint['stats'].get('corrections', 0)
        
        if device:
            model = model.to(device)
        
        return model
