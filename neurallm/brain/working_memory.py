from __future__ import annotations

"""
Working Memory Module for Brain-Like Reasoning.

Implements explicit working memory with:
1. Fixed-size memory slots (like neural workspace theory)
2. Content-based addressing (attention read/write)
3. Temporal decay (forgetting)
4. Consolidation to long-term memory (Hebbian)

This enables multi-step reasoning by maintaining
intermediate results across computation steps.

Reference: Global Workspace Theory (Baars, 1988)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, Tuple
import math


class WorkingMemory(nn.Module):
    """
    Explicit working memory buffer for multi-step reasoning.
    
    Biological analogy:
    - Prefrontal cortex maintains task-relevant information
    - Limited capacity (~7 items, Miller's Law)
    - Decays without rehearsal
    - Strong items consolidate to long-term memory
    
    Args:
        dim: Hidden dimension of memory slots
        num_slots: Number of memory slots (capacity)
        num_heads: Attention heads for read/write
        decay_rate: Rate of temporal decay (0-1, higher = slower decay)
        consolidation_threshold: Activation level to trigger consolidation
        
    Example:
        >>> memory = WorkingMemory(dim=512, num_slots=64)
        >>> # Write to memory
        >>> memory.write(query_vector, content_vector)
        >>> # Read from memory
        >>> retrieved = memory.read(query_vector)
        >>> # Step decay
        >>> memory.step()
    """
    
    def __init__(
        self,
        dim: int,
        num_slots: int = 64,
        num_heads: int = 4,
        decay_rate: float = 0.95,
        consolidation_threshold: float = 0.8,
    ):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.decay_rate = decay_rate
        self.consolidation_threshold = consolidation_threshold
        
        # Memory storage (slots x dim)
        # Initialized as buffer so it persists but isn't a parameter
        self.register_buffer(
            'memory',
            torch.zeros(num_slots, dim)
        )
        
        # Memory activation/strength (how "fresh" each slot is)
        self.register_buffer(
            'activation',
            torch.zeros(num_slots)
        )
        
        # Write head: determines where to write
        self.write_query = nn.Linear(dim, dim)
        self.write_key = nn.Linear(dim, dim)
        self.write_value = nn.Linear(dim, dim)
        
        # Read head: content-based attention retrieval
        self.read_query = nn.Linear(dim, dim)
        self.read_key = nn.Linear(dim, dim)
        self.read_value = nn.Linear(dim, dim)
        
        # Output projection
        self.output_proj = nn.Linear(dim, dim)
        
        # Gating: controls how much memory influences output
        self.gate = nn.Linear(dim * 2, dim)
        
        # Long-term memory consolidation (Hebbian buffer)
        self.register_buffer(
            'long_term_memory',
            torch.zeros(num_slots * 4, dim)  # 4x capacity for long-term
        )
        self.register_buffer(
            'ltm_write_pointer',
            torch.tensor(0)
        )
        
        # Statistics tracking
        self.register_buffer('total_writes', torch.tensor(0))
        self.register_buffer('total_reads', torch.tensor(0))
        self.register_buffer('consolidations', torch.tensor(0))
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize with small weights for stable start."""
        for module in [self.write_query, self.write_key, self.write_value,
                       self.read_query, self.read_key, self.read_value,
                       self.output_proj, self.gate]:
            nn.init.xavier_uniform_(module.weight, gain=0.1)
            nn.init.zeros_(module.bias)
    
    def write(
        self,
        query: Tensor,
        content: Tensor,
        strength: float = 1.0,
    ) -> Tensor:
        """
        Write content to memory using content-based addressing.
        
        The write location is determined by attention between
        the query and existing memory contents.
        
        Args:
            query: Query vector to find write location (batch, dim)
            content: Content to write (batch, dim)
            strength: Write strength (0-1)
            
        Returns:
            Write weights showing where content was stored
        """
        batch_size = query.shape[0]
        
        # Compute write address via attention
        q = self.write_query(query)  # (batch, dim)
        k = self.write_key(self.memory)  # (slots, dim)
        
        # Attention scores
        scale = math.sqrt(self.dim)
        scores = torch.matmul(q, k.T) / scale  # (batch, slots)
        write_weights = F.softmax(scores, dim=-1)  # (batch, slots)
        
        # Prepare content to write
        v = self.write_value(content)  # (batch, dim)
        
        # Write to memory with no_grad - memory is a state buffer, not part of gradient flow
        with torch.no_grad():
            # Average across batch for shared memory
            avg_weights = write_weights.mean(dim=0).detach()  # (slots,)
            avg_content = v.mean(dim=0).detach()  # (dim,)
            
            # Interpolate: memory = (1-w*s)*memory + w*s*content
            write_mask = avg_weights.unsqueeze(-1) * strength  # (slots, 1)
            self.memory = (1 - write_mask) * self.memory + write_mask * avg_content
            
            # Update activation levels
            self.activation = torch.max(
                self.activation,
                avg_weights * strength
            )
            
            self.total_writes += 1
        
        return write_weights
    
    def read(
        self,
        query: Tensor,
        return_weights: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Read from memory using content-based attention.
        
        Args:
            query: Query vector (batch, dim) or (batch, seq, dim)
            return_weights: If True, also return attention weights
            
        Returns:
            Retrieved memory content, optionally with weights
        """
        # Handle 3D input
        original_shape = query.shape
        if query.dim() == 3:
            batch, seq, dim = query.shape
            query = query.view(-1, dim)
        else:
            batch = query.shape[0]
            seq = None
        
        # Compute read address via attention
        q = self.read_query(query)  # (batch, dim)
        k = self.read_key(self.memory)  # (slots, dim)
        v = self.read_value(self.memory)  # (slots, dim)
        
        # Attention scores (weighted by activation)
        scale = math.sqrt(self.dim)
        scores = torch.matmul(q, k.T) / scale  # (batch, slots)
        
        # Weight by activation (prefer recently written slots)
        scores = scores + self.activation.unsqueeze(0).log().clamp(min=-10)
        
        read_weights = F.softmax(scores, dim=-1)  # (batch, slots)
        
        # Retrieve content
        retrieved = torch.matmul(read_weights, v)  # (batch, dim)
        retrieved = self.output_proj(retrieved)
        
        # Restore shape
        if seq is not None:
            retrieved = retrieved.view(batch, seq, -1)
            read_weights = read_weights.view(batch, seq, -1)
        
        self.total_reads += 1
        
        if return_weights:
            return retrieved, read_weights
        return retrieved
    
    def forward(
        self,
        x: Tensor,
        write: bool = True,
        read: bool = True,
    ) -> Tensor:
        """
        Combined read-write operation with gating.
        
        1. Read relevant memory based on input
        2. Optionally write input to memory
        3. Gate combination of input and retrieved memory
        
        Args:
            x: Input tensor (batch, dim) or (batch, seq, dim)
            write: Whether to write input to memory
            read: Whether to read from memory
            
        Returns:
            Gated combination of input and memory
        """
        # Handle 3D input
        original_shape = x.shape
        if x.dim() == 3:
            batch, seq, dim = x.shape
            x_flat = x.view(-1, dim)
        else:
            x_flat = x
            seq = None
        
        output = x_flat
        
        if read:
            # Read from memory
            retrieved = self.read(x_flat)
            
            # Gate: learn how much to use memory vs input
            gate_input = torch.cat([x_flat, retrieved], dim=-1)
            gate = torch.sigmoid(self.gate(gate_input))
            
            output = gate * retrieved + (1 - gate) * x_flat
        
        if write:
            # Write current input to memory
            self.write(x_flat, x_flat)
        
        # Restore shape
        if seq is not None:
            output = output.view(batch, seq, -1)
        
        return output
    
    def step(self):
        """
        Apply temporal decay to memory.
        
        Call this at each timestep to simulate forgetting.
        Strong memories decay slower, weak ones fade quickly.
        """
        with torch.no_grad():
            # Decay activation
            self.activation = self.activation * self.decay_rate
            
            # Check for consolidation to long-term memory
            strong_slots = self.activation > self.consolidation_threshold
            if strong_slots.any():
                self._consolidate(strong_slots)
    
    def _consolidate(self, slots_mask: Tensor):
        """
        Consolidate strong short-term memories to long-term storage.
        
        This is analogous to hippocampal-cortical transfer during sleep.
        
        Args:
            slots_mask: Boolean mask of slots to consolidate
        """
        with torch.no_grad():
            to_consolidate = self.memory[slots_mask]
            
            for content in to_consolidate:
                # Write to long-term memory (circular buffer)
                idx = self.ltm_write_pointer.item()
                self.long_term_memory[idx] = content
                self.ltm_write_pointer = (self.ltm_write_pointer + 1) % self.long_term_memory.shape[0]
                self.consolidations += 1
    
    def read_long_term(self, query: Tensor, top_k: int = 5) -> Tensor:
        """
        Retrieve from long-term memory.
        
        Uses simple cosine similarity for retrieval.
        
        Args:
            query: Query vector (batch, dim)
            top_k: Number of memories to retrieve
            
        Returns:
            Retrieved long-term memories (batch, top_k, dim)
        """
        # Normalize for cosine similarity
        query_norm = F.normalize(query, dim=-1)
        ltm_norm = F.normalize(self.long_term_memory, dim=-1)
        
        # Similarity scores
        scores = torch.matmul(query_norm, ltm_norm.T)  # (batch, ltm_size)
        
        # Top-k retrieval
        top_scores, top_indices = scores.topk(top_k, dim=-1)
        
        # Gather memories
        retrieved = self.long_term_memory[top_indices]  # (batch, top_k, dim)
        
        return retrieved
    
    def clear(self):
        """Clear working memory (but not long-term)."""
        with torch.no_grad():
            self.memory.zero_()
            self.activation.zero_()
    
    def get_stats(self) -> Dict:
        """Get memory statistics."""
        with torch.no_grad():
            return {
                'num_slots': self.num_slots,
                'active_slots': (self.activation > 0.1).sum().item(),
                'avg_activation': self.activation.mean().item(),
                'max_activation': self.activation.max().item(),
                'total_writes': self.total_writes.item(),
                'total_reads': self.total_reads.item(),
                'consolidations': self.consolidations.item(),
                'ltm_fill': min(self.consolidations.item(), self.long_term_memory.shape[0]),
            }


class WorkingMemoryAttention(nn.Module):
    """
    Attention layer that integrates working memory.
    
    Drop-in replacement for standard attention that also
    reads/writes to a shared working memory.
    
    Args:
        dim: Model dimension
        num_heads: Number of attention heads
        memory: Shared WorkingMemory instance
        memory_read: Whether to read from memory
        memory_write: Whether to write to memory
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        memory: Optional[WorkingMemory] = None,
        memory_read: bool = True,
        memory_write: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.memory_read = memory_read
        self.memory_write = memory_write
        
        # Standard attention projections
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        # Memory integration
        self.memory = memory if memory is not None else WorkingMemory(dim)
        self.memory_gate = nn.Linear(dim * 2, dim)
    
    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass with memory integration.
        
        Args:
            x: Input tensor (batch, seq, dim)
            mask: Optional attention mask
            
        Returns:
            Output with memory-augmented attention
        """
        batch, seq, dim = x.shape
        
        # Standard self-attention
        q = self.q_proj(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, v)
        
        # Reshape attention output
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq, dim)
        attn_out = self.out_proj(attn_out)
        
        # Memory integration
        if self.memory_read:
            # Read from memory
            memory_out = self.memory.read(x.mean(dim=1))  # (batch, dim)
            memory_out = memory_out.unsqueeze(1).expand(-1, seq, -1)
            
            # Gate combination
            gate_input = torch.cat([attn_out, memory_out], dim=-1)
            gate = torch.sigmoid(self.memory_gate(gate_input))
            attn_out = gate * memory_out + (1 - gate) * attn_out
        
        if self.memory_write:
            # Write summary to memory
            summary = x.mean(dim=1)  # (batch, dim)
            self.memory.write(summary, summary)
        
        return attn_out
