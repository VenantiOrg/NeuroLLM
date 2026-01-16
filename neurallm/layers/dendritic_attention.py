from __future__ import annotations

"""
Dendritic Attention: Self-attention with dendritic computation.

This replaces standard attention (Q·K/√d → softmax → V) with
dendritic processing, where each attention head is a "branch"
with local non-linearities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict
import math


class DendriticAttention(nn.Module):
    """
    Multi-head attention with dendritic computation.
    
    Instead of standard softmax attention, each head computes
    attention with local thresholding (dendritic spikes).
    
    Key differences from standard attention:
    1. Each head has a learnable attention threshold
    2. Only "spikes" above threshold contribute
    3. Implements sparse, winner-takes-more attention
    
    Args:
        embed_dim: Total embedding dimension
        num_heads: Number of attention heads (branches)
        dropout: Dropout probability
        spike_sharpness: Controls attention sharpness
        causal: If True, use causal masking for autoregressive
        
    Example:
        >>> attn = DendriticAttention(512, num_heads=8, causal=True)
        >>> x = torch.randn(32, 100, 512)  # (batch, seq, dim)
        >>> y = attn(x)
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        spike_sharpness: float = 5.0,
        causal: bool = True,
        learnable_threshold: Optional[bool] = None,
        learnable_temperature: bool = True,
        enable_spikes: bool = True,
        sparse_mode: str = "soft",
        use_sdpa: bool = True,
    ):
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.scale = self.head_dim ** -0.5
        
        # Q, K, V projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Per-head attention thresholds (dendritic property)
        if learnable_threshold is None:
            learnable_threshold = learnable_temperature
        if learnable_threshold:
            self.attention_threshold = nn.Parameter(
                torch.zeros(num_heads)
            )
        else:
            self.register_buffer("attention_threshold", torch.zeros(num_heads))
        
        # Temperature for attention scaling (per-head)
        # Always a buffer (not learnable) - causes gradient issues
        # TODO: Fix gradient flow through temperature scaling
        self.register_buffer("temperature_param", torch.ones(num_heads))
        
        self.register_buffer("spike_sharpness", torch.tensor(spike_sharpness))
        self.enable_spikes = enable_spikes
        self.sparse_mode = sparse_mode
        self.use_sdpa = use_sdpa
        
        self.dropout = nn.Dropout(dropout)
    
    @property
    def temperature(self) -> Tensor:
        """Per-head temperature (always positive)."""
        # Use abs + small epsilon for stable positive values
        return self.temperature_param.abs() + 0.1
    
    def _apply_rope(self, x: Tensor, freqs_cis: Tensor, start_pos: int = 0) -> Tensor:
        """Apply rotary positional embeddings to a tensor."""
        if x.shape[-1] % 2 != 0:
            return x
        seq_len = x.shape[-2]
        freqs = freqs_cis[start_pos:start_pos + seq_len].to(x.device)
        # (seq, head_dim/2) -> (1, 1, seq, head_dim/2)
        freqs = freqs.unsqueeze(0).unsqueeze(0)
        x_float = x.float()
        x_ = x_float.reshape(*x.shape[:-1], -1, 2)
        x_complex = torch.view_as_complex(x_)
        x_out = torch.view_as_real(x_complex * freqs).reshape_as(x_float)
        return x_out.type_as(x)

    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        return_attention: bool = False,
        freqs_cis: Optional[Tensor] = None,
        start_pos: int = 0,
        kv_cache: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Forward pass of dendritic attention.
        
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            attention_mask: Optional mask of shape (batch, seq_len)
            return_attention: If True, also return attention weights
            
        Returns:
            Output of shape (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)  # (batch, seq, embed)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape to (batch, num_heads, seq, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE if provided
        if freqs_cis is not None:
            q = self._apply_rope(q, freqs_cis, start_pos=start_pos)
            k = self._apply_rope(k, freqs_cis, start_pos=start_pos)

        # KV cache for autoregressive decoding
        if kv_cache is not None and kv_cache.get("k") is not None:
            k = torch.cat([kv_cache["k"], k], dim=2)
            v = torch.cat([kv_cache["v"], v], dim=2)
        if kv_cache is not None:
            kv_cache["k"] = k.detach()
            kv_cache["v"] = v.detach()

        # SDPA fast path (no dendritic spikes)
        if self.use_sdpa and not self.enable_spikes and attention_mask is None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=self.causal,
            )
            output = attn_out.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)
            output = self.out_proj(output)
            if return_attention:
                return output, torch.empty(0, device=x.device)
            return output

        q_len = q.size(2)
        k_len = k.size(2)

        # Compute attention scores
        # (batch, heads, seq, seq)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        allowed_mask = None

        # Apply causal mask if needed
        if self.causal:
            q_positions = torch.arange(start_pos, start_pos + q_len, device=x.device)
            k_positions = torch.arange(k_len, device=x.device)
            causal_mask = k_positions.unsqueeze(0) > q_positions.unsqueeze(1)
            attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))
            allowed_mask = ~causal_mask
        
        # Apply attention mask if provided
        if attention_mask is not None:
            # attention_mask: (batch, seq) -> (batch, 1, 1, seq)
            mask = attention_mask.bool()
            if mask.dim() == 2 and mask.shape[1] != k_len:
                if mask.shape[1] == q_len and k_len > q_len:
                    pad_len = k_len - q_len
                    pad = torch.ones(mask.shape[0], pad_len, device=mask.device, dtype=mask.dtype)
                    mask = torch.cat([pad, mask], dim=1)
                elif mask.shape[1] > k_len:
                    mask = mask[:, -k_len:]
                else:
                    pad_len = k_len - mask.shape[1]
                    pad = torch.ones(mask.shape[0], pad_len, device=mask.device, dtype=mask.dtype)
                    mask = torch.cat([pad, mask], dim=1)
            mask = mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(~mask, float('-inf'))
            if allowed_mask is None:
                allowed_mask = mask
            else:
                if allowed_mask.dim() == 2:
                    allowed_mask = allowed_mask.unsqueeze(0).unsqueeze(0)
                allowed_mask = allowed_mask & mask
        
        # Dendritic property: per-head temperature scaling
        # temperature: (num_heads,) -> (1, num_heads, 1, 1)
        temperature = self.temperature.view(1, -1, 1, 1)
        
        # Standard softmax with learned per-head temperature
        attn_scores_scaled = attn_scores / temperature
        # Clamp to prevent overflow in softmax
        attn_scores_scaled = attn_scores_scaled.clamp(min=-100, max=100)
        attn_weights = torch.softmax(attn_scores_scaled, dim=-1)

        # Dendritic spiking gate (per-head thresholding)
        if self.enable_spikes:
            threshold = self.attention_threshold.view(1, -1, 1, 1)
            spike = torch.sigmoid((attn_scores_scaled - threshold) * self.spike_sharpness)
            if not self.training and self.sparse_mode == "hard":
                spike = (attn_scores_scaled > threshold).float()
            attn_weights = attn_weights * spike
            attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)

        if allowed_mask is not None:
            if allowed_mask.dim() == 2:
                allowed_mask = allowed_mask.unsqueeze(0).unsqueeze(0)
            attn_weights = attn_weights * allowed_mask.to(attn_weights.dtype)
            attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        
        # Reshape back
        output = output.transpose(1, 2).contiguous().view(batch_size, q_len, self.embed_dim)
        output = self.out_proj(output)
        
        if return_attention:
            return output, attn_weights
        return output


class DendriticGQA(nn.Module):
    """
    Dendritic Grouped Query Attention.
    
    Like GQA, but with dendritic processing per group.
    More efficient for larger models.
    
    Args:
        embed_dim: Embedding dimension
        num_heads: Number of query heads
        num_kv_heads: Number of key/value heads (groups)
        ... (same as DendriticAttention)
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        dropout: float = 0.0,
        causal: bool = True,
    ):
        super().__init__()
        
        assert num_heads % num_kv_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.num_groups = num_heads // num_kv_heads
        self.causal = causal
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Per-group thresholds
        self.attention_threshold = nn.Parameter(torch.zeros(num_kv_heads))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        
        # Transpose for attention: (batch, heads, seq, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Expand k, v for grouped attention
        k = k.repeat_interleave(self.num_groups, dim=1)
        v = v.repeat_interleave(self.num_groups, dim=1)
        
        # Standard attention computation
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if self.causal:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1
            )
            attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))
        
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        output = torch.matmul(attn_weights, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        
        return self.out_proj(output)
