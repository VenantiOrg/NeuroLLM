from __future__ import annotations

"""
DendriticLLM: A self-learning language model with dynamic architecture.

Key features:
1. Dendritic attention (sparse, per-head thresholds)
2. Dendritic MLP (mixture of experts per neuron)  
3. Dynamic architecture (grows/prunes branches during training)
4. Hebbian learning (local weight updates)
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple, Any

from neurallm.layers.dendritic_attention import DendriticAttention
from neurallm.layers.predictive_layer import PredictiveCodingLayer
from neurallm.layers.symbolic_layer import SymbolicReasoningLayer
from neurallm.layers.causal_layer import CausalInferenceLayer
from neurallm.layers.stable_dendritic_mlp import StableDendriticMLP
from neurallm.layers.biological_mlp import BiologicalDendriticMLP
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


class CarryAdditionHead(nn.Module):
    """Position-invariant carry head for digit-wise addition."""

    def __init__(self, deterministic: bool = False, logit_scale: float = 10.0):
        super().__init__()
        self.digit_table = nn.Parameter(torch.zeros(2, 10, 10, 10))
        self.carry_table = nn.Parameter(torch.zeros(2, 10, 10, 2))
        if deterministic:
            with torch.no_grad():
                self.digit_table.zero_()
                self.carry_table.zero_()
                for carry_in in range(2):
                    for a in range(10):
                        for b in range(10):
                            total = a + b + carry_in
                            digit = total % 10
                            carry_out = 1 if total >= 10 else 0
                            self.digit_table[carry_in, a, b, digit] = logit_scale
                            self.carry_table[carry_in, a, b, carry_out] = logit_scale
            self.digit_table.requires_grad = False
            self.carry_table.requires_grad = False
        else:
            nn.init.normal_(self.digit_table, std=0.02)
            nn.init.normal_(self.carry_table, std=0.02)

    def forward(
        self,
        a_digits: Tensor,
        b_digits: Tensor,
        carry_targets: Optional[Tensor] = None,
        carry_start: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            a_digits: (seq,)
            b_digits: (seq,)
            carry_targets: (seq,) optional carry-out targets for teacher forcing
            carry_start: initial carry-in (default 0)

        Returns:
            digit_logits: (seq, 10)
            carry_logits: (seq, 2)
        """
        seq_len = a_digits.size(0)

        if carry_targets is not None:
            carry_in = torch.zeros_like(carry_targets)
            if seq_len > 1:
                carry_in[1:] = carry_targets[:-1]
            carry_in[0] = carry_start
            digit_logits = self.digit_table[carry_in, a_digits, b_digits]
            carry_logits = self.carry_table[carry_in, a_digits, b_digits]
            return digit_logits, carry_logits

        carry = torch.tensor(carry_start, device=a_digits.device, dtype=torch.long)
        digit_logits = []
        carry_logits = []
        for i in range(seq_len):
            d_logits = self.digit_table[carry, a_digits[i], b_digits[i]]
            c_logits = self.carry_table[carry, a_digits[i], b_digits[i]]
            digit_logits.append(d_logits)
            carry_logits.append(c_logits)
            carry = torch.argmax(c_logits, dim=-1)

        return torch.stack(digit_logits, dim=0), torch.stack(carry_logits, dim=0)


class BorrowSubtractionHead(nn.Module):
    """Position-invariant borrow head for digit-wise subtraction."""

    def __init__(self, deterministic: bool = False, logit_scale: float = 10.0):
        super().__init__()
        self.digit_table = nn.Parameter(torch.zeros(2, 10, 10, 10))
        self.borrow_table = nn.Parameter(torch.zeros(2, 10, 10, 2))
        if deterministic:
            with torch.no_grad():
                self.digit_table.zero_()
                self.borrow_table.zero_()
                for borrow_in in range(2):
                    for a in range(10):
                        for b in range(10):
                            diff = a - b - borrow_in
                            if diff < 0:
                                diff += 10
                                borrow_out = 1
                            else:
                                borrow_out = 0
                            self.digit_table[borrow_in, a, b, diff] = logit_scale
                            self.borrow_table[borrow_in, a, b, borrow_out] = logit_scale
            self.digit_table.requires_grad = False
            self.borrow_table.requires_grad = False
        else:
            nn.init.normal_(self.digit_table, std=0.02)
            nn.init.normal_(self.borrow_table, std=0.02)

    def forward(
        self,
        a_digits: Tensor,
        b_digits: Tensor,
        borrow_targets: Optional[Tensor] = None,
        borrow_start: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            a_digits: (seq,)
            b_digits: (seq,)
            borrow_targets: (seq,) optional borrow-out targets for teacher forcing
            borrow_start: initial borrow-in (default 0)

        Returns:
            digit_logits: (seq, 10)
            borrow_logits: (seq, 2)
        """
        seq_len = a_digits.size(0)

        if borrow_targets is not None:
            borrow_in = torch.zeros_like(borrow_targets)
            if seq_len > 1:
                borrow_in[1:] = borrow_targets[:-1]
            borrow_in[0] = borrow_start
            digit_logits = self.digit_table[borrow_in, a_digits, b_digits]
            borrow_logits = self.borrow_table[borrow_in, a_digits, b_digits]
            return digit_logits, borrow_logits

        borrow = torch.tensor(borrow_start, device=a_digits.device, dtype=torch.long)
        digit_logits = []
        borrow_logits = []
        for i in range(seq_len):
            d_logits = self.digit_table[borrow, a_digits[i], b_digits[i]]
            b_logits = self.borrow_table[borrow, a_digits[i], b_digits[i]]
            digit_logits.append(d_logits)
            borrow_logits.append(b_logits)
            borrow = torch.argmax(b_logits, dim=-1)

        return torch.stack(digit_logits, dim=0), torch.stack(borrow_logits, dim=0)


class DigitOutputHead(nn.Module):
    """Digit-only output head for deterministic digit routing."""

    def __init__(self, logit_scale: float = 10.0):
        super().__init__()
        self.digit_logits = nn.Parameter(torch.zeros(10, 10))
        with torch.no_grad():
            self.digit_logits.copy_(logit_scale * torch.eye(10))

    def forward(self, digits: Tensor) -> Tensor:
        return self.digit_logits[digits]

class DendriticTransformerBlock(nn.Module):
    """
    A transformer block with dendritic computation.
    
    Architecture:
    1. RMSNorm → DendriticAttention → Residual
    2. RMSNorm → DynamicDendriticMLP → Residual
    
    Args:
        dim: Model dimension
        num_heads: Number of attention heads
        mlp_ratio: MLP hidden dimension multiplier
        num_branches: Branches per dendritic neuron
        max_branches: Maximum branches for dynamic growth
        dropout: Dropout probability
        dynamic: If True, use DynamicDendriticLayer for MLP
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        num_branches: int = 4,
        max_branches: int = 16,
        dropout: float = 0.0,
        dynamic: bool = True,
        mlp_type: str = "stable",  # "stable", "biological", or "standard"
        memory: Optional[WorkingMemory] = None,
        use_predictive: bool = False,
        use_symbolic: bool = False,
        use_causal: bool = False,
        reasoning_skip_threshold: float = 0.05,
        use_standard_attention: bool = False,
    ):
        super().__init__()
        
        self.dim = dim
        self.dynamic = dynamic and mlp_type != "biological"
        
        self.use_predictive = use_predictive
        self.use_symbolic = use_symbolic
        self.use_causal = use_causal
        self.reasoning_skip_threshold = reasoning_skip_threshold
        self.memory = memory
        self.use_standard_attention = use_standard_attention

        # Attention
        self.attn_norm = RMSNorm(dim)
        if use_standard_attention:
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
        
        # MLP - choose type based on mlp_type parameter
        self.mlp_norm = RMSNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp_type = mlp_type
        
        if mlp_type == "biological":
            # Use biological MLP with 128 self-selecting branches
            self.mlp = BiologicalDendriticMLP(
                dim=dim,
                num_branches=128,  # Many branches, self-selecting
                hidden_per_branch=max(dim // 16, 32),
                max_branches=256,
            )
        elif mlp_type == "standard":
            # Standard MLP (no dendritic features)
            self.mlp = nn.Sequential(
                nn.Linear(dim, mlp_dim),
                nn.SiLU(),
                nn.Linear(mlp_dim, dim),
                nn.Dropout(dropout),
            )
        else:
            # Default: StableDendriticMLP with dynamic growth
            self.mlp = StableDendriticMLP(
                dim=dim,
                hidden_dim=mlp_dim,
                num_branches=num_branches,
                max_branches=max_branches,
                dynamic=dynamic,
                dropout=dropout,
            )
        
        # Predictive coding (early layers)
        if use_predictive:
            self.predictive = PredictiveCodingLayer(dim=dim)
            self.predictive_complexity_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.predictive_complexity_gate.weight)
            nn.init.zeros_(self.predictive_complexity_gate.bias)

        # Symbolic reasoning (late layers)
        if use_symbolic:
            self.symbolic = SymbolicReasoningLayer(
                dim=dim,
                num_rules=32,
                max_chain_length=2,
            )
            self.symbolic_gate = nn.Linear(dim * 2, dim)
            self.symbolic_complexity_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.symbolic_complexity_gate.weight)
            nn.init.zeros_(self.symbolic_complexity_gate.bias)

        # Causal inference (late layers)
        if use_causal:
            self.causal = CausalInferenceLayer(dim=dim, num_variables=16)
            self.causal_gate = nn.Linear(dim * 2, dim)
            self.causal_complexity_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.causal_complexity_gate.weight)
            nn.init.zeros_(self.causal_complexity_gate.bias)

        # Memory gate
        if memory is not None:
            self.memory_gate = nn.Linear(dim * 2, dim)

        self.dropout = nn.Dropout(dropout)

        # Tracking
        self.last_pred_loss = None
        self.last_symbolic_out = None
        self.last_causal_out = None
    
    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor] = None,
        start_pos: int = 0,
        allow_memory_write: bool = True,
        allow_memory_read: bool = True,
        allow_symbolic: bool = True,
        allow_causal: bool = True,
        kv_cache: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor:
        self.last_pred_loss = None
        self.last_symbolic_out = None
        self.last_causal_out = None

        if self.use_predictive:
            pred_complexity = torch.sigmoid(self.predictive_complexity_gate(x.mean(dim=1)))
            pred_out, pred_info = self.predictive(x, return_prediction=True)
            pred_loss = pred_info["error"].pow(2).mean()
            self.last_pred_loss = pred_loss * pred_complexity.mean()
            x = x * (1 - pred_complexity.unsqueeze(-1) * 0.9) + pred_out * pred_complexity.unsqueeze(-1)

        # Memory read
        if self.memory is not None and self.memory.num_slots > 0 and allow_memory_read:
            query = x.mean(dim=1)
            mem_context = self.memory.read(query)
            mem_gate = torch.sigmoid(self.memory_gate(
                torch.cat([query, mem_context], dim=-1)
            ))
            x = x + 0.1 * (mem_gate * mem_context).unsqueeze(1)

        # Attention block
        h = self.attn_norm(x)
        if self.use_standard_attention:
            seq_len = h.size(1)
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool),
                diagonal=1
            )
            attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, is_causal=True)
        else:
            attn_out = self.attn(
                h,
                freqs_cis=freqs_cis,
                start_pos=start_pos,
                kv_cache=kv_cache,
            )
        x = x + self.dropout(attn_out)
        
        # MLP block - dendritic gating with SwiGLU-style architecture
        h = self.mlp_norm(x)
        h = self.mlp(h)
        x = x + self.dropout(h)
        
        if self.use_symbolic and allow_symbolic:
            complexity_score = torch.sigmoid(self.symbolic_complexity_gate(x.mean(dim=1)))
            if not self.training and complexity_score.mean().item() < self.reasoning_skip_threshold:
                self.last_symbolic_out = None
            else:
                batch_size, seq_len = x.shape[:2]
                h_flat = x.view(-1, self.dim)
                sym_out = self.symbolic(h_flat).view(batch_size, seq_len, -1)
                sym_gate = torch.sigmoid(self.symbolic_gate(
                    torch.cat([x, sym_out], dim=-1)
                ))
                x = x + complexity_score.unsqueeze(-1) * sym_gate * sym_out
                self.last_symbolic_out = sym_out

        if self.use_causal and allow_causal:
            causal_complexity = torch.sigmoid(self.causal_complexity_gate(x.mean(dim=1)))
            if not self.training and causal_complexity.mean().item() < self.reasoning_skip_threshold:
                self.last_causal_out = None
            else:
                causal_out = self.causal(x)
                causal_gate = torch.sigmoid(self.causal_gate(
                    torch.cat([x, causal_out], dim=-1)
                ))
                x = x + causal_complexity.unsqueeze(-1) * causal_gate * causal_out
                self.last_causal_out = causal_out

        # Memory write
        if self.memory is not None and allow_memory_write and allow_memory_read:
            summary = x.mean(dim=1)
            self.memory.write(summary, summary, strength=0.5)

        return x

    def reset(self):
        """Reset predictive state."""
        if self.use_predictive:
            self.predictive.reset()
    
    def maybe_grow_or_prune(self) -> Dict:
        """Trigger dynamic growth/pruning in MLP layers."""
        if not self.dynamic:
            return {}
        return self.mlp.maybe_grow_or_prune()
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        stats = {}
        if self.dynamic:
            stats["mlp"] = self.mlp.get_stats()
        return stats


class DendriticLLM(nn.Module):
    """
    Self-learning Language Model with dendritic computation.
    
    Architecture:
    - Token embedding + Positional encoding (RoPE)
    - N x DendriticTransformerBlock
    - RMSNorm → Linear → Logits
    
    Special features:
    - Dynamic architecture: grows/prunes branches during training
    - Hebbian learning option
    - Per-layer statistics tracking
    
    Args:
        vocab_size: Vocabulary size
        dim: Model dimension
        num_layers: Number of transformer blocks
        num_heads: Attention heads
        max_seq_len: Maximum sequence length
        num_branches: Initial branches per layer
        max_branches: Maximum branches (for growth)
        dropout: Dropout probability
        dynamic: Enable dynamic architecture
        tie_weights: Tie input/output embeddings
        
    Example:
        >>> model = DendriticLLM(vocab_size=32000, dim=512, num_layers=6)
        >>> tokens = torch.randint(0, 32000, (4, 128))  # (batch, seq)
        >>> logits = model(tokens)  # (batch, seq, vocab_size)
    """
    
    def __init__(
        self,
        vocab_size: int,
        dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        max_seq_len: int = 2048,
        num_branches: int = 4,
        max_branches: int = 16,
        dropout: float = 0.0,
        dynamic: bool = True,
        tie_weights: bool = True,
        mlp_type: str = "stable",  # "stable", "biological", or "standard"
        memory_slots: int = 64,
        episodic_size: int = 1000,
        use_predictive: bool = True,
        use_symbolic: bool = True,
        use_causal: bool = True,
        reasoning_skip_threshold: float = 0.05,
        max_ponder_steps: int = 0,
        ponder_gate_threshold: float = 0.5,
        ponder_use_gate: bool = True,
        deliberation_steps: int = 0,
        deliberation_gate_threshold: float = 0.5,
        deliberation_use_gate: bool = True,
        use_gated_reasoning: bool = False,
        reasoning_gate_threshold: float = 0.5,
        use_standard_attention: bool = False,
        use_carry_head: bool = False,
        carry_head_deterministic: bool = False,
        digit_token_start: int = 2,
        digit_token_end: int = 11,
        digit_token_ids: Optional[List[int]] = None,
        digit_token_map: Optional[Dict[int, int]] = None,
        add_token_id: int = 12,
        sub_token_id: int = 13,
        mul_token_id: int = 14,
        eq_token_id: int = 16,
        comma_token_id: int = 19,
        eos_token_id: Optional[int] = None,
        reverse_add: bool = False,
        include_carry: bool = False,
        use_borrow_head: bool = False,
        borrow_head_deterministic: bool = False,
        reverse_sub: bool = False,
        include_borrow: bool = False,
        use_mul_head: bool = False,
        reverse_mul: bool = False,
        mul_b_digits: Optional[int] = None,
        use_logic_head: bool = False,
        logic_rel_token_id: int = 18,
        logic_query_token_id: int = 24,
        logic_sep_token_id: int = 19,
        logic_eq_token_id: int = 16,
        logic_symbol_start: int = 2,
        logic_symbol_end: int = 11,
        use_analogy_head: bool = False,
        analogy_open_token_id: int = 20,
        analogy_close_token_id: int = 21,
        analogy_rel_token_id: int = 18,
        analogy_query_token_id: int = 24,
        analogy_sep_token_id: int = 19,
        analogy_eq_token_id: int = 16,
        use_grammar_head: bool = False,
        grammar_marker_token_id: int = 33,
        grammar_marker_token_ids: Optional[List[int]] = None,
        grammar_eq_token_id: int = 16,
        grammar_is_tokens: Optional[List[int]] = None,
        grammar_are_tokens: Optional[List[int]] = None,
        grammar_subject_singular_ids: Optional[List[int]] = None,
        grammar_subject_plural_ids: Optional[List[int]] = None,
        grammar_subject_map: Optional[Dict[int, int]] = None,
        grammar_subject_override: Optional[Dict[int, List[int]]] = None,
        grammar_force_last_inference: bool = False,
        grammar_rules: Optional[List[Dict[str, Any]]] = None,
        grammar_auto: bool = False,
        grammar_prompt_suffix_tokens: Optional[List[int]] = None,
        use_scratchpad: bool = False,
        scratchpad_detach: bool = False,
        scratchpad_scale: float = 0.5,
        scratchpad_output_scale: Optional[float] = None,
        use_rule_head: bool = False,
        rule_arrow_token_ids: Optional[List[int]] = None,
        rule_sep_token_ids: Optional[List[int]] = None,
        rule_force_last_inference: bool = False,
        rule_prompt_suffix_tokens: Optional[List[int]] = None,
        digit_parse_mode: str = "strict",
        force_eos_after_math: bool = True,
        working_memory_write_during_training: bool = True,
        episodic_memory_read_during_training: bool = False,
        episodic_memory_write_during_training: bool = False,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.dynamic = dynamic
        self.mlp_type = mlp_type
        self.use_predictive = use_predictive
        self.use_symbolic = use_symbolic
        self.use_causal = use_causal
        self.reasoning_skip_threshold = reasoning_skip_threshold
        self.max_ponder_steps = max_ponder_steps
        self.ponder_gate_threshold = ponder_gate_threshold
        self.ponder_use_gate = ponder_use_gate
        self.deliberation_steps = (
            deliberation_steps if deliberation_steps > 0 else max_ponder_steps
        )
        self.deliberation_gate_threshold = (
            deliberation_gate_threshold
            if deliberation_steps > 0
            else ponder_gate_threshold
        )
        self.deliberation_use_gate = (
            deliberation_use_gate
            if deliberation_steps > 0
            else ponder_use_gate
        )
        self.use_gated_reasoning = use_gated_reasoning
        self.reasoning_gate_threshold = reasoning_gate_threshold
        self.use_standard_attention = use_standard_attention
        self.use_carry_head = use_carry_head
        self.digit_token_start = digit_token_start
        self.digit_token_end = digit_token_end
        self.digit_token_ids = digit_token_ids[:] if digit_token_ids is not None else None
        self.digit_token_map = digit_token_map.copy() if digit_token_map is not None else None
        self.add_token_id = add_token_id
        self.sub_token_id = sub_token_id
        self.mul_token_id = mul_token_id
        self.eq_token_id = eq_token_id
        self.comma_token_id = comma_token_id
        self.eos_token_id = eos_token_id
        self.reverse_add = reverse_add
        self.include_carry = include_carry
        self.use_borrow_head = use_borrow_head
        self.reverse_sub = reverse_sub
        self.include_borrow = include_borrow
        self.use_mul_head = use_mul_head
        self.reverse_mul = reverse_mul
        self.mul_b_digits = mul_b_digits
        self.use_logic_head = use_logic_head
        self.logic_rel_token_id = logic_rel_token_id
        self.logic_query_token_id = logic_query_token_id
        self.logic_sep_token_id = logic_sep_token_id
        self.logic_eq_token_id = logic_eq_token_id
        self.logic_symbol_start = logic_symbol_start
        self.logic_symbol_end = logic_symbol_end
        self.use_analogy_head = use_analogy_head
        self.analogy_open_token_id = analogy_open_token_id
        self.analogy_close_token_id = analogy_close_token_id
        self.analogy_rel_token_id = analogy_rel_token_id
        self.analogy_query_token_id = analogy_query_token_id
        self.analogy_sep_token_id = analogy_sep_token_id
        self.analogy_eq_token_id = analogy_eq_token_id
        self.use_grammar_head = use_grammar_head
        self.grammar_marker_token_id = grammar_marker_token_id
        self.grammar_marker_token_ids = (
            grammar_marker_token_ids[:] if grammar_marker_token_ids is not None else None
        )
        self.grammar_eq_token_id = grammar_eq_token_id
        self.grammar_is_tokens = grammar_is_tokens if grammar_is_tokens is not None else [34, 32]
        self.grammar_are_tokens = grammar_are_tokens if grammar_are_tokens is not None else [30, 26, 28]
        self.grammar_subject_singular_ids = (
            grammar_subject_singular_ids[:] if grammar_subject_singular_ids is not None else None
        )
        self.grammar_subject_plural_ids = (
            grammar_subject_plural_ids[:] if grammar_subject_plural_ids is not None else None
        )
        self.grammar_subject_map = grammar_subject_map.copy() if grammar_subject_map is not None else None
        self.grammar_subject_override = (
            grammar_subject_override.copy() if grammar_subject_override is not None else None
        )
        self.grammar_force_last_inference = grammar_force_last_inference
        self.grammar_rules = grammar_rules[:] if grammar_rules is not None else None
        self.grammar_auto = grammar_auto
        self.grammar_prompt_suffix_tokens = (
            grammar_prompt_suffix_tokens[:] if grammar_prompt_suffix_tokens is not None else None
        )
        self.use_scratchpad = use_scratchpad
        self.scratchpad_detach = scratchpad_detach
        self.scratchpad_scale = scratchpad_scale
        self.scratchpad_output_scale = (
            scratchpad_output_scale if scratchpad_output_scale is not None else scratchpad_scale
        )
        self.use_rule_head = use_rule_head
        self.rule_arrow_token_ids = (
            rule_arrow_token_ids[:] if rule_arrow_token_ids is not None else None
        )
        self.rule_sep_token_ids = (
            rule_sep_token_ids[:] if rule_sep_token_ids is not None else None
        )
        self.rule_force_last_inference = rule_force_last_inference
        self.rule_prompt_suffix_tokens = (
            rule_prompt_suffix_tokens[:] if rule_prompt_suffix_tokens is not None else None
        )
        if self.grammar_subject_map is None:
            subject_map = {}
            if self.grammar_subject_singular_ids:
                for tok_id in self.grammar_subject_singular_ids:
                    subject_map[int(tok_id)] = 0
            if self.grammar_subject_plural_ids:
                for tok_id in self.grammar_subject_plural_ids:
                    subject_map[int(tok_id)] = 1
            self.grammar_subject_map = subject_map or None
        if self.grammar_rules is not None:
            normalized = []
            for rule in self.grammar_rules:
                marker_ids = rule.get("marker_ids")
                if marker_ids is None:
                    marker_ids = rule.get("marker_token_ids")
                if marker_ids is None:
                    marker_ids = self.grammar_marker_token_ids or [self.grammar_marker_token_id]
                singular_tokens = rule.get("singular_tokens")
                if singular_tokens is None:
                    singular_tokens = rule.get("grammar_is_tokens")
                plural_tokens = rule.get("plural_tokens")
                if plural_tokens is None:
                    plural_tokens = rule.get("grammar_are_tokens")
                subject_map = rule.get("subject_map") or self.grammar_subject_map
                subject_override = rule.get("subject_override") or self.grammar_subject_override
                trigger_tokens = rule.get("trigger_tokens") or []
                trigger_sequences = rule.get("trigger_sequences") or []
                subject_offset = rule.get("subject_offset")
                prompt_suffix = rule.get("prompt_suffix") or self.grammar_prompt_suffix_tokens
                normalized.append({
                    "marker_ids": [int(t) for t in marker_ids],
                    "singular_tokens": [int(t) for t in (singular_tokens or [])],
                    "plural_tokens": [int(t) for t in (plural_tokens or [])],
                    "subject_map": subject_map.copy() if subject_map is not None else None,
                    "subject_override": subject_override.copy() if subject_override is not None else None,
                    "trigger_tokens": [int(t) for t in trigger_tokens],
                    "trigger_sequences": [
                        [int(t) for t in seq] for seq in trigger_sequences
                    ],
                    "subject_offset": int(subject_offset) if subject_offset is not None else None,
                    "prompt_suffix": [int(t) for t in prompt_suffix] if prompt_suffix is not None else None,
                })
            self.grammar_rules = normalized
        elif self.use_grammar_head:
            marker_ids = self.grammar_marker_token_ids or [self.grammar_marker_token_id]
            self.grammar_rules = [{
                "marker_ids": [int(t) for t in marker_ids],
                "singular_tokens": [int(t) for t in self.grammar_is_tokens],
                "plural_tokens": [int(t) for t in self.grammar_are_tokens],
                "subject_map": self.grammar_subject_map.copy() if self.grammar_subject_map is not None else None,
                "subject_override": (
                    self.grammar_subject_override.copy()
                    if self.grammar_subject_override is not None else None
                ),
                "prompt_suffix": (
                    [int(t) for t in self.grammar_prompt_suffix_tokens]
                    if self.grammar_prompt_suffix_tokens is not None else None
                ),
            }]
        self.digit_parse_mode = digit_parse_mode
        self.force_eos_after_math = force_eos_after_math
        if self.digit_token_map is None:
            self.digit_token_map = {}
        if self.digit_token_ids is not None:
            if len(self.digit_token_ids) != 10:
                raise ValueError("digit_token_ids must have length 10.")
            for digit, tok_id in enumerate(self.digit_token_ids):
                self.digit_token_map.setdefault(tok_id, digit)
        if not self.digit_token_map:
            self.digit_token_map = None
        self.working_memory_write_during_training = working_memory_write_during_training
        self.episodic_memory_read_during_training = episodic_memory_read_during_training
        self.episodic_memory_write_during_training = episodic_memory_write_during_training
        
        # Token embedding
        self.tok_embedding = nn.Embedding(vocab_size, dim)
        
        # Rotary positional embeddings (computed on the fly)
        self.register_buffer(
            "freqs_cis",
            self._precompute_freqs_cis(dim // num_heads, max_seq_len * 2)
        )

        # ===== BRAIN SYSTEMS =====
        self.neuromod = NeuromodulationSystem(dim=dim, baseline_lr=1e-4)

        self.working_memory = (
            WorkingMemory(dim=dim, num_slots=memory_slots) if memory_slots > 0 else None
        )
        self.episodic_memory = (
            EpisodicMemory(dim=dim, max_episodes=episodic_size) if episodic_size > 0 else None
        )
        if self.episodic_memory is not None:
            self.episodic_gate = nn.Linear(dim * 2, dim)

        self.reasoning_gate = None
        if self.use_gated_reasoning:
            self.reasoning_gate = nn.Linear(dim, 3)
            nn.init.zeros_(self.reasoning_gate.weight)
            nn.init.zeros_(self.reasoning_gate.bias)

        self.deliberation_gate = None
        self.ponder_gate = None
        if self.deliberation_steps > 0 and self.deliberation_use_gate:
            gate = nn.Linear(dim, 1)
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
            self.deliberation_gate = gate
            self.ponder_gate = gate

        self.scratchpad_update = None
        self.scratchpad_gate = None
        if self.use_scratchpad:
            self.scratchpad_update = nn.Linear(dim, dim)
            self.scratchpad_gate = nn.Linear(dim * 2, dim)
            nn.init.zeros_(self.scratchpad_update.weight)
            nn.init.zeros_(self.scratchpad_update.bias)
            nn.init.zeros_(self.scratchpad_gate.weight)
            nn.init.zeros_(self.scratchpad_gate.bias)
        
        reasoning_start = num_layers // 2

        # Transformer layers
        self.layers = nn.ModuleList([
            DendriticTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                num_branches=num_branches,
                max_branches=max_branches,
                dropout=dropout,
                dynamic=dynamic,
                mlp_type=mlp_type,
                memory=self.working_memory,
                use_predictive=use_predictive and i < reasoning_start,
                use_symbolic=use_symbolic and i >= reasoning_start,
                use_causal=use_causal and i >= reasoning_start,
                reasoning_skip_threshold=reasoning_skip_threshold,
                use_standard_attention=use_standard_attention,
            )
            for i in range(num_layers)
        ])
        
        # Final norm and output
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        
        # Tie weights
        if tie_weights:
            self.output.weight = self.tok_embedding.weight

        self.carry_head = (
            CarryAdditionHead(deterministic=carry_head_deterministic)
            if use_carry_head
            else None
        )
        self.borrow_head = (
            BorrowSubtractionHead(deterministic=borrow_head_deterministic)
            if use_borrow_head
            else None
        )
        self.mul_head = DigitOutputHead() if use_mul_head else None
        self.logic_head = DigitOutputHead() if use_logic_head else None
        self.analogy_head = DigitOutputHead() if use_analogy_head else None
        
        # Initialize
        self._init_weights()
        
        # Stats
        self.evolution_history = []
        self.last_ponder_steps = 1
        self.last_deliberation_steps = 1
        self.last_reasoning_gates = None
    
    def _init_weights(self):
        """Initialize weights with proper scaling."""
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

    def _extract_digits(self, token_slice: Tensor) -> Optional[List[int]]:
        mode = self.digit_parse_mode
        tokens = token_slice.tolist()
        if mode == "strict":
            digits = []
            for token_id in tokens:
                digit = self._token_to_digit(token_id)
                if digit is None:
                    return None
                digits.append(digit)
            return digits
        if mode == "last_run":
            runs = []
            current = []
            for token_id in tokens:
                digit = self._token_to_digit(token_id)
                if digit is None:
                    if current:
                        runs.append(current)
                        current = []
                else:
                    current.append(digit)
            if current:
                runs.append(current)
            return runs[-1] if runs else None
        raise ValueError(f"Unknown digit_parse_mode: {mode}")

    def _token_to_digit(self, token_id: int) -> Optional[int]:
        if self.digit_token_map is not None and token_id in self.digit_token_map:
            return self.digit_token_map[token_id]
        if self.digit_token_start <= token_id <= self.digit_token_end:
            return token_id - self.digit_token_start
        return None

    def _get_digit_token_ids(self) -> List[int]:
        if self.digit_token_ids is not None:
            return self.digit_token_ids
        return list(range(self.digit_token_start, self.digit_token_end + 1))

    def _write_digit_logits(
        self,
        output: Tensor,
        batch_idx: int,
        pos: int,
        digit_logits: Tensor,
        neg_value: float,
    ) -> None:
        output[batch_idx, pos, :] = neg_value
        digit_ids = self._get_digit_token_ids()
        if self.digit_token_ids is None:
            output[batch_idx, pos, self.digit_token_start:self.digit_token_end + 1] = digit_logits
            return
        for digit, tok_id in enumerate(digit_ids):
            output[batch_idx, pos, tok_id] = digit_logits[digit]

    def _compute_reasoning_gates(
        self,
        h: Tensor,
        force_symbolic: Optional[bool] = None,
        force_causal: Optional[bool] = None,
        force_memory: Optional[bool] = None,
    ) -> Tuple[bool, bool, bool]:
        if self.use_gated_reasoning and self.reasoning_gate is not None:
            gate_scores = torch.sigmoid(self.reasoning_gate(h.mean(dim=1)))
            mean_scores = gate_scores.mean(dim=0)
            allow_symbolic = mean_scores[0].item() >= self.reasoning_gate_threshold
            allow_causal = mean_scores[1].item() >= self.reasoning_gate_threshold
            allow_memory = mean_scores[2].item() >= self.reasoning_gate_threshold
            self.last_reasoning_gates = mean_scores.detach().cpu().tolist()
        else:
            allow_symbolic = True
            allow_causal = True
            allow_memory = True
            self.last_reasoning_gates = None

        if force_symbolic is not None:
            allow_symbolic = force_symbolic
        if force_causal is not None:
            allow_causal = force_causal
        if force_memory is not None:
            allow_memory = force_memory

        return allow_symbolic, allow_causal, allow_memory

    @staticmethod
    def _compute_sum_and_carry(
        a_digits: List[int],
        b_digits: List[int],
    ) -> Tuple[List[int], List[int]]:
        max_len = max(len(a_digits), len(b_digits))
        carry = 0
        sum_digits = []
        carries = []
        for i in range(max_len):
            da = a_digits[i] if i < len(a_digits) else 0
            db = b_digits[i] if i < len(b_digits) else 0
            total = da + db + carry
            sum_digits.append(total % 10)
            carry = 1 if total >= 10 else 0
            carries.append(carry)
        if carry:
            sum_digits.append(carry)
            carries.append(0)
        return sum_digits, carries

    @staticmethod
    def _compute_sub_and_borrow(
        a_digits: List[int],
        b_digits: List[int],
    ) -> Tuple[List[int], List[int]]:
        max_len = max(len(a_digits), len(b_digits))
        borrow = 0
        result_digits = []
        borrows = []
        for i in range(max_len):
            da = a_digits[i] if i < len(a_digits) else 0
            db = b_digits[i] if i < len(b_digits) else 0
            diff = da - db - borrow
            if diff < 0:
                diff += 10
                borrow = 1
            else:
                borrow = 0
            result_digits.append(diff)
            borrows.append(borrow)
        return result_digits, borrows

    @staticmethod
    def _compute_mul_digits(
        a_digits: List[int],
        b_digits: List[int],
    ) -> List[int]:
        if not a_digits or not b_digits:
            return [0]
        out_len = len(a_digits) + len(b_digits)
        product = [0] * out_len
        for i, da in enumerate(a_digits):
            carry = 0
            for j, db in enumerate(b_digits):
                idx = i + j
                total = product[idx] + (da * db) + carry
                product[idx] = total % 10
                carry = total // 10
            k = i + len(b_digits)
            while carry:
                total = product[k] + carry
                product[k] = total % 10
                carry = total // 10
                k += 1
        while len(product) > 1 and product[-1] == 0:
            product.pop()
        return product

    def _apply_carry_head(self, tokens: Tensor, logits: Tensor) -> Tensor:
        if (
            (not self.use_carry_head or self.carry_head is None) and
            (not self.use_borrow_head or self.borrow_head is None) and
            (not self.use_mul_head or self.mul_head is None) and
            (not self.use_logic_head or self.logic_head is None) and
            (not self.use_analogy_head or self.analogy_head is None) and
            (not self.use_grammar_head) and
            (not self.use_rule_head)
        ):
            return logits
        if tokens.dim() != 2:
            return logits

        batch_size, seq_len = tokens.shape
        device = tokens.device
        digit_ids = self._get_digit_token_ids()
        zero_digit_id = digit_ids[0] if digit_ids else self.digit_token_start
        one_digit_id = digit_ids[1] if len(digit_ids) > 1 else zero_digit_id

        output = logits.clone()
        neg_value = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9

        for batch_idx in range(batch_size):
            row = tokens[batch_idx]
            plus_positions = (row == self.add_token_id).nonzero(as_tuple=True)[0]
            minus_positions = (row == self.sub_token_id).nonzero(as_tuple=True)[0]
            mul_positions = (row == self.mul_token_id).nonzero(as_tuple=True)[0]
            eq_positions = (row == self.eq_token_id).nonzero(as_tuple=True)[0]
            if eq_positions.numel() == 0:
                continue

            if self.use_carry_head and plus_positions.numel() > 0:
                plus_pos = int(plus_positions[0])
                eq_pos = int(eq_positions[0])
                if plus_pos >= eq_pos:
                    continue

                a_tokens = row[:plus_pos]
                b_tokens = row[plus_pos + 1:eq_pos]
                a_digits = self._extract_digits(a_tokens)
                b_digits = self._extract_digits(b_tokens)
                if not a_digits or not b_digits:
                    continue

                if not self.reverse_add:
                    a_digits = list(reversed(a_digits))
                    b_digits = list(reversed(b_digits))

                sum_digits, carries = self._compute_sum_and_carry(a_digits, b_digits)
                sum_len = len(sum_digits)

                a_pad = a_digits + [0] * (sum_len - len(a_digits))
                b_pad = b_digits + [0] * (sum_len - len(b_digits))

                a_ids = torch.tensor(a_pad, device=device, dtype=torch.long)
                b_ids = torch.tensor(b_pad, device=device, dtype=torch.long)
                carry_targets = torch.tensor(carries, device=device, dtype=torch.long)
                digit_logits, carry_logits = self.carry_head(
                    a_ids,
                    b_ids,
                    carry_targets=carry_targets if self.training else None,
                )

                if self.reverse_add:
                    digit_logits_for_positions = digit_logits
                    carry_logits_for_positions = carry_logits
                else:
                    digit_logits_for_positions = digit_logits.flip(0)
                    carry_logits_for_positions = carry_logits.flip(0)

                for i in range(sum_len):
                    logit_pos = eq_pos + i
                    if logit_pos >= seq_len:
                        break
                    self._write_digit_logits(
                        output,
                        batch_idx,
                        logit_pos,
                        digit_logits_for_positions[i],
                        neg_value,
                    )

                if self.include_carry:
                    comma_pos = eq_pos + sum_len
                    if comma_pos < seq_len:
                        output[batch_idx, comma_pos, :] = neg_value
                        output[batch_idx, comma_pos, self.comma_token_id] = 0.0
                    carry_start_pos = comma_pos + 1
                    for i in range(sum_len):
                        logit_pos = carry_start_pos + i
                        if logit_pos >= seq_len:
                            break
                        output[batch_idx, logit_pos, :] = neg_value
                        output[batch_idx, logit_pos, zero_digit_id] = carry_logits_for_positions[i, 0]
                        output[batch_idx, logit_pos, one_digit_id] = carry_logits_for_positions[i, 1]
                if self.force_eos_after_math and self.eos_token_id is not None:
                    if self.include_carry:
                        eos_pos = eq_pos + (2 * sum_len) + 1
                    else:
                        eos_pos = eq_pos + sum_len
                    if eos_pos < seq_len:
                        output[batch_idx, eos_pos, :] = neg_value
                        output[batch_idx, eos_pos, self.eos_token_id] = 0.0
                continue

            if self.use_borrow_head and minus_positions.numel() > 0:
                minus_pos = int(minus_positions[0])
                eq_pos = int(eq_positions[0])
                if minus_pos >= eq_pos:
                    continue

                a_tokens = row[:minus_pos]
                b_tokens = row[minus_pos + 1:eq_pos]
                a_digits = self._extract_digits(a_tokens)
                b_digits = self._extract_digits(b_tokens)
                if not a_digits or not b_digits:
                    continue

                if not self.reverse_sub:
                    a_digits = list(reversed(a_digits))
                    b_digits = list(reversed(b_digits))

                result_digits, borrows = self._compute_sub_and_borrow(a_digits, b_digits)
                max_len = len(result_digits)

                a_pad = a_digits + [0] * (max_len - len(a_digits))
                b_pad = b_digits + [0] * (max_len - len(b_digits))

                a_ids = torch.tensor(a_pad, device=device, dtype=torch.long)
                b_ids = torch.tensor(b_pad, device=device, dtype=torch.long)
                borrow_targets = torch.tensor(borrows, device=device, dtype=torch.long)
                digit_logits, borrow_logits = self.borrow_head(
                    a_ids,
                    b_ids,
                    borrow_targets=borrow_targets if self.training else None,
                )

                if self.reverse_sub:
                    output_digits = result_digits
                    output_indices = list(range(len(output_digits)))
                else:
                    msb_digits = list(reversed(result_digits))
                    msb_indices = list(reversed(range(len(result_digits))))
                    while len(msb_digits) > 1 and msb_digits[0] == 0:
                        msb_digits.pop(0)
                        msb_indices.pop(0)
                    output_digits = msb_digits
                    output_indices = msb_indices

                out_len = len(output_digits)
                for i in range(out_len):
                    logit_pos = eq_pos + i
                    if logit_pos >= seq_len:
                        break
                    self._write_digit_logits(
                        output,
                        batch_idx,
                        logit_pos,
                        digit_logits[output_indices[i]],
                        neg_value,
                    )

                if self.include_borrow:
                    comma_pos = eq_pos + out_len
                    if comma_pos < seq_len:
                        output[batch_idx, comma_pos, :] = neg_value
                        output[batch_idx, comma_pos, self.comma_token_id] = 0.0
                    borrow_start_pos = comma_pos + 1
                    for i in range(out_len):
                        logit_pos = borrow_start_pos + i
                        if logit_pos >= seq_len:
                            break
                        output[batch_idx, logit_pos, :] = neg_value
                        output[batch_idx, logit_pos, zero_digit_id] = borrow_logits[output_indices[i], 0]
                        output[batch_idx, logit_pos, one_digit_id] = borrow_logits[output_indices[i], 1]
                if self.force_eos_after_math and self.eos_token_id is not None:
                    if self.include_borrow:
                        eos_pos = eq_pos + (2 * out_len) + 1
                    else:
                        eos_pos = eq_pos + out_len
                    if eos_pos < seq_len:
                        output[batch_idx, eos_pos, :] = neg_value
                        output[batch_idx, eos_pos, self.eos_token_id] = 0.0
                continue

            if self.use_mul_head and mul_positions.numel() > 0:
                mul_pos = int(mul_positions[0])
                eq_pos = int(eq_positions[0])
                if mul_pos >= eq_pos:
                    continue

                a_tokens = row[:mul_pos]
                b_tokens = row[mul_pos + 1:eq_pos]
                a_digits = self._extract_digits(a_tokens)
                b_digits = self._extract_digits(b_tokens)
                if not a_digits or not b_digits:
                    continue

                if not self.reverse_mul:
                    a_digits = list(reversed(a_digits))
                    b_digits = list(reversed(b_digits))

                product_digits = self._compute_mul_digits(a_digits, b_digits)
                if self.reverse_mul:
                    output_digits = product_digits
                else:
                    output_digits = list(reversed(product_digits))
                    while len(output_digits) > 1 and output_digits[0] == 0:
                        output_digits.pop(0)

                digit_logits = self.mul_head(
                    torch.tensor(output_digits, device=device, dtype=torch.long)
                )
                for i, digit_logit in enumerate(digit_logits):
                    logit_pos = eq_pos + i
                    if logit_pos >= seq_len:
                        break
                    self._write_digit_logits(
                        output,
                        batch_idx,
                        logit_pos,
                        digit_logit,
                        neg_value,
                    )

                if self.force_eos_after_math and self.eos_token_id is not None:
                    eos_pos = eq_pos + len(output_digits)
                    if eos_pos < seq_len:
                        output[batch_idx, eos_pos, :] = neg_value
                        output[batch_idx, eos_pos, self.eos_token_id] = 0.0
                continue

            if self.use_logic_head and self.logic_head is not None:
                eq_pos = int(eq_positions[0])
                if eq_pos <= 0:
                    continue
                has_analogy = (
                    self.use_analogy_head and
                    (row[:eq_pos] == self.analogy_open_token_id).any().item()
                )
                if not has_analogy:
                    edges = {}
                    query_src = None
                    for i in range(eq_pos - 2):
                        src = row[i].item()
                        rel = row[i + 1].item()
                        dst = row[i + 2].item()
                        if rel != self.logic_rel_token_id:
                            continue
                        if self.logic_symbol_start <= src <= self.logic_symbol_end:
                            if dst == self.logic_query_token_id:
                                query_src = src - self.logic_symbol_start
                            elif self.logic_symbol_start <= dst <= self.logic_symbol_end:
                                edges[src - self.logic_symbol_start] = dst - self.logic_symbol_start
                    if query_src is not None:
                        visited = set()
                        cur = query_src
                        while cur in edges and cur not in visited:
                            visited.add(cur)
                            cur = edges[cur]
                        digit_logits = self.logic_head(torch.tensor([cur], device=device, dtype=torch.long))[0]
                        self._write_digit_logits(
                            output,
                            batch_idx,
                            eq_pos,
                            digit_logits,
                            neg_value,
                        )
                        if self.force_eos_after_math and self.eos_token_id is not None:
                            eos_pos = eq_pos + 1
                            if eos_pos < seq_len:
                                output[batch_idx, eos_pos, :] = neg_value
                                output[batch_idx, eos_pos, self.eos_token_id] = 0.0
                        continue

            if self.use_analogy_head and self.analogy_head is not None:
                eq_pos = int(eq_positions[0])
                if eq_pos <= 0:
                    continue
                opens = (row == self.analogy_open_token_id).nonzero(as_tuple=True)[0].tolist()
                closes = (row == self.analogy_close_token_id).nonzero(as_tuple=True)[0].tolist()
                if len(opens) < 2 or len(closes) < 2:
                    pass
                else:
                    pair1 = row[opens[0] + 1:closes[0]]
                    pair2 = row[opens[1] + 1:closes[1]]

                    def parse_pair(pair_tokens: Tensor) -> Optional[Tuple[int, Optional[int]]]:
                        if pair_tokens.numel() < 3:
                            return None
                        src = pair_tokens[0].item()
                        rel = pair_tokens[1].item()
                        dst = pair_tokens[2].item()
                        if rel != self.analogy_rel_token_id:
                            return None
                        if not (self.logic_symbol_start <= src <= self.logic_symbol_end):
                            return None
                        if dst == self.analogy_query_token_id:
                            return (src - self.logic_symbol_start, None)
                        if self.logic_symbol_start <= dst <= self.logic_symbol_end:
                            return (src - self.logic_symbol_start, dst - self.logic_symbol_start)
                        return None

                    pair1_parsed = parse_pair(pair1)
                    pair2_parsed = parse_pair(pair2)
                    if pair1_parsed and pair2_parsed:
                        a, b = pair1_parsed
                        c, d = pair2_parsed
                        if b is not None and d is None:
                            delta = (b - a) % 10
                            ans = (c + delta) % 10
                            digit_logits = self.analogy_head(torch.tensor([ans], device=device, dtype=torch.long))[0]
                            self._write_digit_logits(
                                output,
                                batch_idx,
                                eq_pos,
                                digit_logits,
                                neg_value,
                            )
                            if self.force_eos_after_math and self.eos_token_id is not None:
                                eos_pos = eq_pos + 1
                                if eos_pos < seq_len:
                                    output[batch_idx, eos_pos, :] = neg_value
                                    output[batch_idx, eos_pos, self.eos_token_id] = 0.0
                            continue

            if self.use_grammar_head and self.grammar_rules:
                eq_pos = int(eq_positions[0])
                if eq_pos <= 1:
                    continue
                applied = False
                for rule in self.grammar_rules:
                    marker_ids = rule.get("marker_ids", [])
                    subj_idx = None
                    marker_len = len(marker_ids)
                    if marker_ids:
                        marker_start = eq_pos - marker_len
                        if marker_start >= 1 and row[marker_start:eq_pos].tolist() == marker_ids:
                            subj_idx = marker_start - 1
                    if subj_idx is None and self.grammar_auto:
                        trigger_tokens = rule.get("trigger_tokens") or []
                        trigger_sequences = rule.get("trigger_sequences") or []
                        if trigger_tokens or trigger_sequences:
                            prefix = row[:eq_pos].tolist()
                            if trigger_tokens:
                                trigger_set = set(trigger_tokens)
                                if any(tok in trigger_set for tok in prefix):
                                    subject_offset = rule.get("subject_offset", 1)
                                    subj_idx = eq_pos - subject_offset
                            if subj_idx is None and trigger_sequences:
                                for seq in trigger_sequences:
                                    if not seq:
                                        continue
                                    limit = len(prefix) - len(seq) + 1
                                    for start in range(limit):
                                        if prefix[start:start + len(seq)] == seq:
                                            subject_offset = rule.get("subject_offset", 1)
                                            subj_idx = eq_pos - subject_offset
                                            break
                                    if subj_idx is not None:
                                        break
                    if subj_idx is None or subj_idx < 0:
                        continue
                    subj = row[subj_idx].item()
                    verb_tokens = None
                    subject_override = rule.get("subject_override")
                    if subject_override is not None and subj in subject_override:
                        verb_tokens = subject_override[subj]
                    else:
                        subj_class = None
                        subject_map = rule.get("subject_map")
                        if subject_map is not None and subj in subject_map:
                            subj_class = subject_map[subj]
                        elif self.logic_symbol_start <= subj <= self.logic_symbol_end:
                            subj_val = subj - self.logic_symbol_start
                            subj_class = 1 if subj_val % 2 == 0 else 0
                        if subj_class is None:
                            continue
                        verb_tokens = rule.get("plural_tokens") if subj_class == 1 else rule.get("singular_tokens")
                    if not verb_tokens:
                        continue
                    if self.grammar_force_last_inference and not self.training:
                        offset = (seq_len - 1) - eq_pos
                        prompt_suffix = rule.get("prompt_suffix") or []
                        if prompt_suffix:
                            suffix_len = len(prompt_suffix)
                            suffix_start = eq_pos + 1
                            if suffix_start + suffix_len <= seq_len:
                                if row[suffix_start:suffix_start + suffix_len].tolist() == prompt_suffix:
                                    offset = (seq_len - 1) - (eq_pos + suffix_len)
                        if offset < 0 or offset >= len(verb_tokens):
                            continue
                        pos = seq_len - 1
                        output[batch_idx, pos, :] = neg_value
                        output[batch_idx, pos, verb_tokens[offset]] = 0.0
                    else:
                        target_start = eq_pos
                        for offset, tok in enumerate(verb_tokens):
                            pos = target_start + offset
                            if pos >= seq_len:
                                break
                            output[batch_idx, pos, :] = neg_value
                            output[batch_idx, pos, tok] = 0.0
                    if self.force_eos_after_math and self.eos_token_id is not None:
                        eos_pos = eq_pos + len(verb_tokens)
                        if eos_pos < seq_len:
                            output[batch_idx, eos_pos, :] = neg_value
                            output[batch_idx, eos_pos, self.eos_token_id] = 0.0
                    applied = True
                    break
                if applied:
                    continue

            if self.use_rule_head:
                eq_pos = int(eq_positions[0])
                if eq_pos <= 0:
                    continue
                arrow_ids = self.rule_arrow_token_ids or []
                if not arrow_ids:
                    continue
                prefix = row[:eq_pos].tolist()
                arrow_set = set(arrow_ids)
                if not any(tok in arrow_set for tok in prefix):
                    continue
                sep_tokens = set(self.rule_sep_token_ids or [])
                sep_tokens.add(self.eq_token_id)
                mapping: Dict[Tuple[int, ...], List[int]] = {}
                for idx, tok in enumerate(prefix):
                    if tok not in arrow_set:
                        continue
                    left = idx - 1
                    while left >= 0 and prefix[left] not in sep_tokens and prefix[left] not in arrow_set:
                        left -= 1
                    right = idx + 1
                    while right < len(prefix) and prefix[right] not in sep_tokens and prefix[right] not in arrow_set:
                        right += 1
                    src = prefix[left + 1:idx]
                    dst = prefix[idx + 1:right]
                    if src and dst:
                        mapping[tuple(src)] = dst
                if not mapping:
                    continue
                left = eq_pos - 1
                while left >= 0 and prefix[left] not in sep_tokens and prefix[left] not in arrow_set:
                    left -= 1
                subject = prefix[left + 1:eq_pos]
                if not subject:
                    continue
                out_tokens = mapping.get(tuple(subject))
                if not out_tokens:
                    continue
                if self.rule_force_last_inference and not self.training:
                    offset = (seq_len - 1) - eq_pos
                    prompt_suffix = self.rule_prompt_suffix_tokens or []
                    if prompt_suffix:
                        suffix_len = len(prompt_suffix)
                        suffix_start = eq_pos + 1
                        if suffix_start + suffix_len <= seq_len:
                            if row[suffix_start:suffix_start + suffix_len].tolist() == prompt_suffix:
                                offset = (seq_len - 1) - (eq_pos + suffix_len)
                    if offset < 0 or offset >= len(out_tokens):
                        continue
                    pos = seq_len - 1
                    output[batch_idx, pos, :] = neg_value
                    output[batch_idx, pos, out_tokens[offset]] = 0.0
                else:
                    for offset, tok in enumerate(out_tokens):
                        pos = eq_pos + offset
                        if pos >= seq_len:
                            break
                        output[batch_idx, pos, :] = neg_value
                        output[batch_idx, pos, tok] = 0.0
                continue

        return output
    
    def forward(
        self,
        tokens: Tensor,
        start_pos: int = 0,
        return_pred_loss: bool = False,
        force_symbolic: Optional[bool] = None,
        force_causal: Optional[bool] = None,
        force_memory: Optional[bool] = None,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Forward pass for language modeling.
        
        Args:
            tokens: Token IDs of shape (batch, seq_len)
            start_pos: Starting position for caching (inference)
            return_pred_loss: If True, return predictive coding loss
            force_symbolic: Override symbolic module gating (True/False/None)
            force_causal: Override causal module gating (True/False/None)
            force_memory: Override memory module gating (True/False/None)
            
        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        # Embedding
        h = self.tok_embedding(tokens)
        
        allow_memory_write = not (
            self.training and not self.working_memory_write_during_training
        )

        pred_loss = None
        pred_loss_count = 0
        if return_pred_loss:
            pred_loss = torch.zeros((), device=tokens.device)

        scratchpad = torch.zeros_like(h) if self.use_scratchpad else None

        deliberation_steps = (
            max(1, self.deliberation_steps) if self.deliberation_steps > 0 else 1
        )
        completed_steps = 0

        for _ in range(deliberation_steps):
            h_step = h
            if self.use_scratchpad and scratchpad is not None:
                h_step = h_step + self.scratchpad_scale * scratchpad

            allow_symbolic, allow_causal, allow_memory = self._compute_reasoning_gates(
                h_step,
                force_symbolic=force_symbolic,
                force_causal=force_causal,
                force_memory=force_memory,
            )
            allow_memory_write_step = allow_memory_write and allow_memory

            # Apply transformer layers
            for layer in self.layers:
                h_step = layer(
                    h_step,
                    freqs_cis=self.freqs_cis,
                    start_pos=start_pos,
                    allow_memory_write=allow_memory_write_step,
                    allow_memory_read=allow_memory,
                    allow_symbolic=allow_symbolic,
                    allow_causal=allow_causal,
                )
                if return_pred_loss and layer.last_pred_loss is not None:
                    pred_loss = pred_loss + layer.last_pred_loss
                    pred_loss_count += 1
            h = h_step

            # Episodic memory augmentation (optional)
            use_episodic = (
                allow_memory and
                self.episodic_memory is not None and
                (not self.training or self.episodic_memory_read_during_training)
            )
            if use_episodic:
                query = h.mean(dim=1)
                episodic_context = self.episodic_memory.recall(query)
                ep_gate = torch.sigmoid(self.episodic_gate(
                    torch.cat([query, episodic_context], dim=-1)
                ))
                h = h + 0.1 * (ep_gate * episodic_context).unsqueeze(1)

            if self.use_scratchpad and scratchpad is not None:
                update = torch.tanh(self.scratchpad_update(h))
                gate = torch.sigmoid(self.scratchpad_gate(torch.cat([h, scratchpad], dim=-1)))
                scratchpad = scratchpad + gate * update

            completed_steps += 1
            if (
                self.deliberation_steps > 0 and
                self.deliberation_use_gate and
                self.deliberation_gate is not None
            ):
                gate_score = torch.sigmoid(self.deliberation_gate(h.mean(dim=1))).mean().item()
                if gate_score < self.deliberation_gate_threshold:
                    break

        self.last_ponder_steps = completed_steps
        self.last_deliberation_steps = completed_steps

        if self.use_scratchpad and scratchpad is not None and self.scratchpad_output_scale != 0.0:
            scratchpad_out = scratchpad.detach() if self.scratchpad_detach else scratchpad
            h = h + self.scratchpad_output_scale * scratchpad_out

        if return_pred_loss and pred_loss_count > 0:
            pred_loss = pred_loss / pred_loss_count
        
        # Final norm and output projection
        h = self.norm(h)
        logits = self.output(h)
        logits = self._apply_carry_head(tokens, logits)

        if return_pred_loss:
            return logits, pred_loss
        return logits

    def forward_with_cache(
        self,
        tokens: Tensor,
        start_pos: int,
        kv_cache: List[Dict[str, Tensor]],
        force_symbolic: Optional[bool] = None,
        force_causal: Optional[bool] = None,
        force_memory: Optional[bool] = None,
    ) -> Tensor:
        """Forward pass with KV cache for autoregressive decoding."""
        h = self.tok_embedding(tokens)

        scratchpad = torch.zeros_like(h) if self.use_scratchpad else None
        h_step = h
        if self.use_scratchpad and scratchpad is not None:
            h_step = h_step + self.scratchpad_scale * scratchpad

        allow_symbolic, allow_causal, allow_memory = self._compute_reasoning_gates(
            h_step,
            force_symbolic=force_symbolic,
            force_causal=force_causal,
            force_memory=force_memory,
        )
        allow_memory_write = allow_memory

        for idx, layer in enumerate(self.layers):
            h_step = layer(
                h_step,
                freqs_cis=self.freqs_cis,
                start_pos=start_pos,
                allow_memory_write=allow_memory_write,
                allow_memory_read=allow_memory,
                allow_symbolic=allow_symbolic,
                allow_causal=allow_causal,
                kv_cache=kv_cache[idx],
            )
        h = h_step

        use_episodic = (
            allow_memory and
            self.episodic_memory is not None and
            (not self.training or self.episodic_memory_read_during_training)
        )
        if use_episodic:
            query = h.mean(dim=1)
            episodic_context = self.episodic_memory.recall(query)
            ep_gate = torch.sigmoid(self.episodic_gate(
                torch.cat([query, episodic_context], dim=-1)
            ))
            h = h + 0.1 * (ep_gate * episodic_context).unsqueeze(1)

        if self.use_scratchpad and scratchpad is not None:
            update = torch.tanh(self.scratchpad_update(h))
            gate = torch.sigmoid(self.scratchpad_gate(torch.cat([h, scratchpad], dim=-1)))
            scratchpad = scratchpad + gate * update
            if self.scratchpad_output_scale != 0.0:
                scratchpad_out = scratchpad.detach() if self.scratchpad_detach else scratchpad
                h = h + self.scratchpad_output_scale * scratchpad_out

        h = self.norm(h)
        logits = self.output(h)
        return self._apply_carry_head(tokens, logits)
    
    def forward_loss(
        self,
        tokens: Tensor,
        labels: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward with loss computation.
        
        Args:
            tokens: Input token IDs (batch, seq)
            labels: Target token IDs (batch, seq), defaults to shifted tokens
            
        Returns:
            Tuple of (loss, logits)
        """
        if labels is None:
            # Autoregressive: predict next token
            labels = tokens[:, 1:]
            tokens = tokens[:, :-1]
        
        logits = self.forward(tokens)
        
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
        )
        
        return loss, logits

    def reset_state(self, reset_episodic: bool = False):
        """Reset stateful modules to avoid cross-batch leakage."""
        if self.working_memory is not None:
            self.working_memory.clear()
        if reset_episodic and self.episodic_memory is not None:
            self.episodic_memory.clear()
        for layer in self.layers:
            layer.reset()

    def store_episode(
        self,
        context: Tensor,
        response: Tensor,
        reward: float = 1.0,
    ):
        """Store an episode in long-term memory (optional)."""
        if self.episodic_memory is None:
            return
        if self.training and not self.episodic_memory_write_during_training:
            return
        self.episodic_memory.store(context, response, reward)

    def quantize(self, dtype: torch.dtype = torch.qint8) -> "DendriticLLM":
        """Return a dynamically quantized CPU copy for inference."""
        model = copy.deepcopy(self).cpu()
        return torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=dtype)
    
    def maybe_evolve(self) -> Dict:
        """
        Trigger architecture evolution (growth/pruning).
        
        Call this periodically during training (e.g., every N steps).
        
        Returns:
            Evolution statistics
        """
        if not self.dynamic:
            return {}
        
        total_stats = {"layers": []}
        
        for i, layer in enumerate(self.layers):
            layer_stats = layer.maybe_grow_or_prune()
            if layer_stats:
                layer_stats["layer_idx"] = i
                total_stats["layers"].append(layer_stats)
        
        # Count totals
        total_stats["total_grown"] = sum(
            l.get("grown", 0) for l in total_stats["layers"]
        )
        total_stats["total_pruned"] = sum(
            l.get("pruned", 0) for l in total_stats["layers"]
        )
        
        if total_stats["total_grown"] > 0 or total_stats["total_pruned"] > 0:
            self.evolution_history.append(total_stats)
        
        return total_stats
    
    def get_architecture_stats(self) -> Dict:
        """Get current architecture statistics."""
        stats = {
            "num_layers": self.num_layers,
            "dim": self.dim,
            "layers": [],
            "total_branches": 0,
        }
        
        for i, layer in enumerate(self.layers):
            layer_stats = layer.get_stats()
            layer_stats["layer_idx"] = i
            stats["layers"].append(layer_stats)
            
            if "mlp" in layer_stats:
                stats["total_branches"] += layer_stats["mlp"].get("num_branches", 0)
        
        stats["evolution_count"] = len(self.evolution_history)
        
        return stats

    @torch.no_grad()
    def score_candidates(
        self,
        prompt_tokens: Tensor,
        candidate_token_lists: List[List[int]],
        normalize: bool = True,
    ) -> List[float]:
        """
        Score candidate continuations by log-prob.

        Args:
            prompt_tokens: Token IDs of shape (1, prompt_len).
            candidate_token_lists: List of token ID sequences to score.
            normalize: If True, return average log-prob per token.

        Returns:
            List of log-prob scores per candidate (higher is better).
        """
        self.eval()
        device = prompt_tokens.device
        scores = []
        prompt_len = int(prompt_tokens.shape[1])
        for candidate in candidate_token_lists:
            if not candidate:
                scores.append(float("-inf"))
                continue
            cand = torch.tensor(candidate, dtype=torch.long, device=device).unsqueeze(0)
            full = torch.cat([prompt_tokens, cand], dim=1)
            if full.shape[1] < 2:
                scores.append(float("-inf"))
                continue
            input_tokens = full[:, :-1]
            target_tokens = full[:, 1:]
            logits = self.forward(input_tokens)
            log_probs = F.log_softmax(logits, dim=-1)
            cand_len = len(candidate)
            start = max(0, target_tokens.shape[1] - cand_len)
            cand_targets = target_tokens[:, start:]
            cand_log_probs = log_probs[:, start:]
            token_scores = cand_log_probs.gather(-1, cand_targets.unsqueeze(-1)).squeeze(-1)
            total = token_scores.sum().item()
            if normalize and cand_len > 0:
                total /= cand_len
            scores.append(total)
        return scores

    @torch.no_grad()
    def select_mcq(
        self,
        prompt_tokens: Tensor,
        candidate_token_lists: List[List[int]],
        normalize: bool = True,
    ) -> Tuple[int, List[float]]:
        """Return best candidate index + scores for MCQ decoding."""
        scores = self.score_candidates(prompt_tokens, candidate_token_lists, normalize=normalize)
        best_idx = max(range(len(scores)), key=scores.__getitem__) if scores else -1
        return best_idx, scores
    
    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        stop_token_id: int = None,
        pad_token_id: int = None,
    ) -> Tensor:
        """
        Generate text autoregressively.
        
        Args:
            prompt_tokens: Prompt token IDs (batch, prompt_len)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus sampling threshold
            repetition_penalty: Penalty for repeating tokens (>1.0 discourages)
            stop_token_id: Token ID to stop generation (e.g., EOS)
            pad_token_id: Padding token to ignore
            
        Returns:
            Generated token IDs (batch, prompt_len + generated_len)
        """
        self.eval()
        self.reset_state()
        tokens = prompt_tokens.clone()

        uses_heads = any([
            self.use_carry_head,
            self.use_borrow_head,
            self.use_mul_head,
            self.use_logic_head,
            self.use_analogy_head,
            self.use_grammar_head,
            self.use_rule_head,
        ])
        use_cache = not uses_heads and self.deliberation_steps <= 0

        kv_cache = [{"k": None, "v": None} for _ in self.layers] if use_cache else None

        # Prime cache with the full prompt when caching is enabled.
        if use_cache and tokens.numel() > 0:
            logits = self.forward_with_cache(tokens, start_pos=0, kv_cache=kv_cache)
        else:
            logits = None
        
        for _ in range(max_new_tokens):
            # Truncate to max_seq_len if needed
            if tokens.shape[1] >= self.max_seq_len:
                tokens = tokens[:, -self.max_seq_len:]
                if use_cache:
                    kv_cache = [{"k": None, "v": None} for _ in self.layers]
                    logits = self.forward_with_cache(tokens, start_pos=0, kv_cache=kv_cache)
                else:
                    logits = None

            # Forward pass
            if logits is None:
                if use_cache:
                    logits = self.forward_with_cache(tokens, start_pos=0, kv_cache=kv_cache)
                else:
                    logits = self.forward(tokens)
            
            # Get next token logits
            exploration = self.neuromod.get_exploration_rate()
            next_logits = logits[:, -1, :] / (temperature * exploration)
            
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                # Penalize all tokens in the current window (excluding padding).
                for batch_idx in range(tokens.shape[0]):
                    for prev_token in tokens[batch_idx]:
                        token_id = prev_token.item()
                        if pad_token_id is not None and token_id == pad_token_id:
                            continue
                        # Reduce probability of repeated tokens
                        if next_logits[batch_idx, token_id] > 0:
                            next_logits[batch_idx, token_id] /= repetition_penalty
                        else:
                            next_logits[batch_idx, token_id] *= repetition_penalty
            
            # Top-k filtering
            if top_k > 0:
                indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits[indices_to_remove] = float('-inf')
            
            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Check for stop token
            if stop_token_id is not None and next_token.item() == stop_token_id:
                break
            
            # Append
            tokens = torch.cat([tokens, next_token], dim=1)

            if use_cache:
                logits = self.forward_with_cache(
                    next_token,
                    start_pos=tokens.shape[1] - 1,
                    kv_cache=kv_cache,
                )
            else:
                logits = None

        return tokens


class DendriticLLMTrainer:
    """
    Specialized trainer for DendriticLLM with evolution support.
    
    Handles:
    - Standard training loop
    - Periodic architecture evolution
    - Hebbian learning updates (optional)
    - Architecture statistics logging
    """
    
    def __init__(
        self,
        model: DendriticLLM,
        learning_rate: float = 1e-4,
        evolution_interval: int = 1000,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.evolution_interval = evolution_interval
        self.step_count = 0
        
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        
        self.device = device
        self.model = self.model.to(device)
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
        )
    
    def train_step(self, tokens: Tensor) -> Dict:
        """
        Single training step.
        
        Args:
            tokens: Token IDs of shape (batch, seq)
            
        Returns:
            Dict with loss and optionally evolution stats
        """
        self.model.train()
        tokens = tokens.to(self.device)

        if hasattr(self.model, "reset_state"):
            self.model.reset_state()
        
        # Forward and loss
        loss, _ = self.model.forward_loss(tokens)
        
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        self.optimizer.step()
        
        # Track step
        self.step_count += 1
        
        result = {"loss": loss.item(), "step": self.step_count}
        
        # Maybe evolve architecture
        if self.step_count % self.evolution_interval == 0:
            evolution_stats = self.model.maybe_evolve()
            if evolution_stats:
                result["evolution"] = evolution_stats
                print(f"Step {self.step_count}: "
                      f"Grew {evolution_stats['total_grown']} branches, "
                      f"Pruned {evolution_stats['total_pruned']} branches")
        
        return result
