from __future__ import annotations

"""
Dendritic Layer: Efficient batched computation of multiple dendritic neurons.

This is the main building block for networks, replacing nn.Linear.
Instead of creating out_features separate DendriticNeuron objects,
we batch all computations for efficiency.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Literal, Tuple
import math

from neurallm.core.masks import (
    create_contiguous_mask,
    create_random_mask,
    create_overlapping_mask,
    create_learnable_mask,
)


class DendriticLayer(nn.Module):
    """
    A layer of dendritic neurons - drop-in replacement for nn.Linear.
    
    Each output neuron has multiple dendritic branches that each process
    a subset of inputs, apply local non-linearities, and aggregate at the soma.
    
    Efficiently batches computation across all neurons.
    
    Args:
        in_features: Input dimension
        out_features: Number of neurons (output dimension)
        num_branches: Branches per neuron (default: 4)
        mask_type: How to partition inputs
        spike_sharpness: Controls sigmoid steepness
        learnable_thresholds: If True, thresholds are learnable parameters
        branch_threshold: Initial threshold for dendritic spikes
        soma_threshold: Initial threshold for somatic gating
        competitive: If True, branches compete via softmax-like normalization
        return_branch_info: If True, forward returns (output, branch_spikes)
        
    Example:
        >>> layer = DendriticLayer(784, 256, num_branches=8)
        >>> x = torch.randn(32, 784)
        >>> y = layer(x)  # shape: (32, 256)
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_branches: int = 4,
        mask_type: Literal["contiguous", "random", "overlapping", "learnable"] = "contiguous",
        spike_sharpness: float = 10.0,
        learnable_thresholds: bool = True,
        branch_threshold: float = 0.5,
        soma_threshold: float = 1.0,
        competitive: bool = False,
        return_branch_info: bool = False,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_branches = num_branches
        self.mask_type = mask_type
        self.competitive = competitive
        self.return_branch_info = return_branch_info
        
        # Branch weights: (out_features, num_branches, in_features)
        # Each neuron has num_branches branches, each with full input weights
        self.branch_weights = nn.Parameter(
            torch.empty(out_features, num_branches, in_features)
        )
        
        # Branch biases: (out_features, num_branches)
        self.branch_biases = nn.Parameter(
            torch.zeros(out_features, num_branches)
        )
        
        # Create mask: (num_branches, in_features)
        # Same mask pattern is shared across all neurons
        if mask_type == "learnable":
            self.mask = nn.Parameter(
                create_learnable_mask(num_branches, in_features, "contiguous")
            )
        else:
            mask_fn = {
                "contiguous": create_contiguous_mask,
                "random": create_random_mask,
                "overlapping": create_overlapping_mask,
            }[mask_type]
            self.register_buffer("mask", mask_fn(num_branches, in_features))
        
        # Dendritic thresholds: can be per-branch or per-neuron-per-branch
        if learnable_thresholds:
            # Per-neuron-per-branch thresholds for maximum expressivity
            self.branch_thresholds = nn.Parameter(
                torch.full((out_features, num_branches), branch_threshold)
            )
            self.soma_thresholds = nn.Parameter(
                torch.full((out_features,), soma_threshold)
            )
        else:
            self.register_buffer(
                "branch_thresholds",
                torch.full((out_features, num_branches), branch_threshold)
            )
            self.register_buffer(
                "soma_thresholds",
                torch.full((out_features,), soma_threshold)
            )
        
        # Spike sharpness (controls sigmoid steepness)
        self.register_buffer("spike_sharpness", torch.tensor(spike_sharpness))
        self.register_buffer("soma_sharpness", torch.tensor(5.0))
        
        # Optional: Per-branch gates for competitive routing
        if competitive:
            self.branch_gates = nn.Parameter(
                torch.ones(out_features, num_branches)
            )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with proper scaling for dendritic structure."""
        # Use Kaiming initialization scaled for the effective fan-in
        # Each branch sees only a fraction of inputs
        effective_fan_in = self.in_features / self.num_branches
        std = math.sqrt(2.0 / effective_fan_in)
        
        nn.init.normal_(self.branch_weights, mean=0.0, std=std)
        nn.init.zeros_(self.branch_biases)
    
    def _get_effective_mask(self) -> Tensor:
        """Get the effective mask, handling learnable case."""
        if self.mask_type == "learnable":
            return torch.sigmoid(self.mask * 5)  # Sharpen soft mask
        return self.mask
    
    def forward(self, x: Tensor) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Forward pass through dendritic layer.
        
        Args:
            x: Input tensor of shape (batch, in_features) or (batch, seq, in_features)
            
        Returns:
            If return_branch_info=False: Output of shape (batch, out_features) or (batch, seq, out_features)
            If return_branch_info=True: Tuple of (output, branch_spikes)
        """
        # Handle 3D input (batch, seq, features) for sequence models
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, _ = x.shape
            x = x.view(batch_size * seq_len, self.in_features)
        else:
            batch_size = x.shape[0]
            seq_len = None
        
        # Get effective mask
        mask = self._get_effective_mask()  # (num_branches, in_features)
        
        # Apply mask to weights
        # (out_features, num_branches, in_features) * (num_branches, in_features)
        masked_weights = self.branch_weights * mask.unsqueeze(0)
        
        # Compute branch activity for all neurons
        # x: (batch, in_features)
        # masked_weights: (out_features, num_branches, in_features)
        # -> branch_activity: (batch, out_features, num_branches)
        branch_activity = torch.einsum('bi,oni->bon', x, masked_weights)
        # Now: (batch, out_features, num_branches)
        branch_activity = branch_activity + self.branch_biases  # Add biases
        
        # Apply dendritic spike (soft threshold)
        # (batch, out_features, num_branches)
        branch_spikes = torch.sigmoid(
            (branch_activity - self.branch_thresholds) * self.spike_sharpness
        )
        
        # Apply competitive gating if enabled
        if self.competitive:
            gate_weights = torch.softmax(self.branch_gates, dim=-1)
            branch_spikes = branch_spikes * gate_weights
        
        # Somatic integration: sum across branches
        # (batch, out_features)
        soma_potential = branch_spikes.sum(dim=-1)
        
        # Somatic threshold
        output = torch.sigmoid(
            (soma_potential - self.soma_thresholds) * self.soma_sharpness
        )
        
        # Restore 3D shape if input was 3D
        if seq_len is not None:
            output = output.view(batch_size, seq_len, self.out_features)
            branch_spikes = branch_spikes.view(batch_size, seq_len, self.out_features, self.num_branches)
        
        if self.return_branch_info:
            return output, branch_spikes
        return output
    
    def get_branch_spikes(self, x: Tensor) -> Tensor:
        """Get branch spike patterns (for visualization/analysis)."""
        mask = self._get_effective_mask()
        masked_weights = self.branch_weights * mask.unsqueeze(0)
        
        branch_activity = torch.einsum('bi,oni->bon', x, masked_weights)
        branch_activity = branch_activity + self.branch_biases
        
        return torch.sigmoid(
            (branch_activity - self.branch_thresholds) * self.spike_sharpness
        )
    
    def get_effective_weights(self) -> Tensor:
        """Get masked weights (for visualization)."""
        mask = self._get_effective_mask()
        return self.branch_weights * mask.unsqueeze(0)
    
    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"num_branches={self.num_branches}, "
            f"mask_type={self.mask_type}"
        )
    
    def __repr__(self) -> str:
        """Detailed string representation for debugging."""
        return (
            f"{self.__class__.__name__}(\n"
            f"  in_features={self.in_features},\n"
            f"  out_features={self.out_features},\n"
            f"  num_branches={self.num_branches},\n"
            f"  mask_type='{self.mask_type}',\n"
            f"  competitive={self.competitive},\n"
            f"  params={sum(p.numel() for p in self.parameters()):,}\n"
            f")"
        )


class DendriticLayerWithRouter(nn.Module):
    """
    Advanced dendritic layer with learned routing (true MoE style).
    
    Instead of fixed input partitioning, this layer learns which
    branches should process which patterns, similar to modern MoE
    architectures but at the neuron level.
    
    Args:
        in_features: Input dimension
        out_features: Output dimension  
        num_branches: Number of branches (experts) per neuron
        top_k: Number of branches to activate per sample (sparse routing)
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_branches: int = 8,
        top_k: int = 2,
        spike_sharpness: float = 10.0,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_branches = num_branches
        self.top_k = top_k
        
        # Router: learns which branches to activate
        # Maps input to branch relevance scores
        self.router = nn.Linear(in_features, num_branches)
        
        # Branch weights (full connectivity, routing handles sparsity)
        self.branch_weights = nn.Parameter(
            torch.empty(out_features, num_branches, in_features)
        )
        self.branch_biases = nn.Parameter(
            torch.zeros(out_features, num_branches)
        )
        
        # Thresholds
        self.branch_thresholds = nn.Parameter(
            torch.full((out_features, num_branches), 0.5)
        )
        self.soma_thresholds = nn.Parameter(
            torch.zeros(out_features)
        )
        
        self.register_buffer("spike_sharpness", torch.tensor(spike_sharpness))
        
        self._init_weights()
    
    def _init_weights(self):
        std = math.sqrt(2.0 / (self.in_features / self.num_branches))
        nn.init.normal_(self.branch_weights, mean=0.0, std=std)
        nn.init.zeros_(self.branch_biases)
        nn.init.xavier_uniform_(self.router.weight)
        nn.init.zeros_(self.router.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward with learned routing.
        
        Args:
            x: Input tensor of shape (batch, in_features) or (batch, seq, in_features)
            
        Returns:
            Output of shape (batch, out_features) or (batch, seq, out_features)
        """
        # Handle 3D input
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, _ = x.shape
            x = x.reshape(batch_size * seq_len, self.in_features)
        else:
            batch_size = x.shape[0]
            seq_len = None
        
        # Routing: get branch relevance scores
        # (batch, num_branches)
        router_logits = self.router(x)
        
        # Top-k sparse routing
        router_weights, selected_branches = torch.topk(
            router_logits, self.top_k, dim=-1
        )
        router_weights = torch.softmax(router_weights, dim=-1)
        
        # Create routing mask
        # (batch, num_branches)
        routing_mask = torch.zeros_like(router_logits)
        routing_mask.scatter_(1, selected_branches, router_weights)
        
        # Compute all branch activities
        # (batch, out_features, num_branches)
        branch_activity = torch.einsum('bi,oni->bon', x, self.branch_weights)
        branch_activity = branch_activity + self.branch_biases
        
        # Apply dendritic spike
        branch_spikes = torch.sigmoid(
            (branch_activity - self.branch_thresholds) * self.spike_sharpness
        )
        
        # Apply routing weights
        # (batch, out_features, num_branches) * (batch, 1, num_branches)
        routed_spikes = branch_spikes * routing_mask.unsqueeze(1)
        
        # Somatic aggregation
        soma_potential = routed_spikes.sum(dim=-1)
        output = torch.sigmoid(soma_potential - self.soma_thresholds)
        
        # Restore 3D shape
        if seq_len is not None:
            output = output.view(batch_size, seq_len, self.out_features)
        
        return output
    
    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"num_branches={self.num_branches}, "
            f"top_k={self.top_k}"
        )
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  in_features={self.in_features},\n"
            f"  out_features={self.out_features},\n"
            f"  num_branches={self.num_branches},\n"
            f"  top_k={self.top_k},\n"
            f"  params={sum(p.numel() for p in self.parameters()):,}\n"
            f")"
        )
