"""
Dendritic Neuron: The fundamental building block.

A single dendritic neuron with multiple branches (experts) that each
process a subset of inputs, apply local thresholds, and feed into
a somatic aggregation.

This implements the "Neuron as Mixture-of-Experts" architecture.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Literal

from neurallm.core.masks import (
    create_contiguous_mask,
    create_random_mask,
    create_overlapping_mask,
    create_learnable_mask,
)
from neurallm.core.activations import DendriticSpike, SomaticGate, GatedDendriticSpike


class DendriticNeuron(nn.Module):
    """
    A biologically-inspired neuron with dendritic computation.
    
    Architecture:
    1. Input → Multiple Dendritic Branches (each sees subset of inputs)
    2. Each branch applies local weights + threshold (dendritic spike)
    3. Soma aggregates branch outputs + final threshold
    
    This is a single neuron. For a full layer, use DendriticLayer which
    efficiently batches multiple DendriticNeurons.
    
    Args:
        num_inputs: Total input dimension
        num_branches: Number of dendritic branches (experts)
        mask_type: How to partition inputs among branches
            - "contiguous": Sequential chunks
            - "random": Random partitioning
            - "overlapping": Overlapping receptive fields
            - "learnable": Soft learnable mask
        branch_threshold: Initial threshold for dendritic spike (default: 0.5)
        soma_threshold: Minimum branches to fire soma (default: 1.0)
        spike_sharpness: Controls sigmoid steepness (default: 10.0)
        learnable_thresholds: If True, thresholds are learnable
        competitive_branches: If True, branches compete via softmax
        soma_mode: Aggregation mode - "sum", "mean", or "max"
        
    Example:
        >>> neuron = DendriticNeuron(num_inputs=100, num_branches=4)
        >>> x = torch.randn(32, 100)  # batch of 32
        >>> y = neuron(x)  # shape: (32,)
    """
    
    def __init__(
        self,
        num_inputs: int,
        num_branches: int,
        mask_type: Literal["contiguous", "random", "overlapping", "learnable"] = "contiguous",
        branch_threshold: float = 0.5,
        soma_threshold: float = 1.0,
        spike_sharpness: float = 10.0,
        learnable_thresholds: bool = True,
        competitive_branches: bool = False,
        soma_mode: str = "sum",
    ):
        super().__init__()
        
        self.num_inputs = num_inputs
        self.num_branches = num_branches
        self.mask_type = mask_type
        self.competitive_branches = competitive_branches
        
        # Branch weights: each branch has weights for ALL inputs,
        # but the mask zeros out the ones it shouldn't see
        self.branch_weights = nn.Parameter(
            torch.randn(num_branches, num_inputs) * 0.1
        )
        
        # Branch biases
        self.branch_biases = nn.Parameter(
            torch.zeros(num_branches)
        )
        
        # Create or register mask
        if mask_type == "learnable":
            self.mask = nn.Parameter(
                create_learnable_mask(num_branches, num_inputs, "contiguous")
            )
        else:
            mask_fn = {
                "contiguous": create_contiguous_mask,
                "random": create_random_mask,
                "overlapping": create_overlapping_mask,
            }[mask_type]
            self.register_buffer("mask", mask_fn(num_branches, num_inputs))
        
        # Dendritic spike activation (per-branch thresholds)
        if competitive_branches:
            self.dendritic_spike = GatedDendriticSpike(
                num_branches=num_branches,
                base_threshold=branch_threshold,
                sharpness=spike_sharpness,
                competitive=True,
                learnable_gates=True,
            )
        else:
            self.dendritic_spike = DendriticSpike(
                threshold=branch_threshold,
                sharpness=spike_sharpness,
                learnable_threshold=learnable_thresholds,
            )
        
        # Somatic integration
        self.soma = SomaticGate(
            num_branches=num_branches,
            threshold=soma_threshold,
            learnable=learnable_thresholds,
            mode=soma_mode,
        )
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through dendritic neuron.
        
        Args:
            x: Input tensor of shape (batch_size, num_inputs)
            
        Returns:
            Output tensor of shape (batch_size,)
        """
        # Apply mask to get effective weights
        # For learnable mask, use sigmoid to keep in [0, 1]
        if self.mask_type == "learnable":
            effective_mask = torch.sigmoid(self.mask * 5)  # Sharpen
        else:
            effective_mask = self.mask
        
        masked_weights = self.branch_weights * effective_mask
        
        # Compute branch activity: (batch, num_branches)
        # Each branch processes its subset of inputs
        branch_activity = torch.matmul(x, masked_weights.t()) + self.branch_biases
        
        # Apply dendritic spike (local threshold per branch)
        branch_spikes = self.dendritic_spike(branch_activity)
        
        # Somatic integration
        output = self.soma(branch_spikes)
        
        return output
    
    def get_branch_activity(self, x: Tensor) -> Tensor:
        """Get raw branch activity before spike (for visualization)."""
        if self.mask_type == "learnable":
            effective_mask = torch.sigmoid(self.mask * 5)
        else:
            effective_mask = self.mask
        
        masked_weights = self.branch_weights * effective_mask
        return torch.matmul(x, masked_weights.t()) + self.branch_biases
    
    def get_branch_spikes(self, x: Tensor) -> Tensor:
        """Get branch spike outputs (for visualization)."""
        branch_activity = self.get_branch_activity(x)
        return self.dendritic_spike(branch_activity)
    
    def get_effective_weights(self) -> Tensor:
        """Get the masked weights (for visualization)."""
        if self.mask_type == "learnable":
            effective_mask = torch.sigmoid(self.mask * 5)
        else:
            effective_mask = self.mask
        return self.branch_weights * effective_mask
    
    def extra_repr(self) -> str:
        return (
            f"num_inputs={self.num_inputs}, "
            f"num_branches={self.num_branches}, "
            f"mask_type={self.mask_type}"
        )


class SimpleDendriticNeuron(nn.Module):
    """
    Simplified dendritic neuron for educational purposes.
    
    This is a minimal implementation showing the core concept
    without the advanced features (learnable masks, competitive gates, etc.)
    
    Args:
        num_inputs: Total input dimension
        num_branches: Number of dendritic branches
        threshold: Branch firing threshold
    """
    
    def __init__(
        self,
        num_inputs: int,
        num_branches: int,
        threshold: float = 0.5,
    ):
        super().__init__()
        
        self.num_inputs = num_inputs
        self.num_branches = num_branches
        
        # Weights for each branch
        self.weights = nn.Parameter(torch.randn(num_branches, num_inputs) * 0.1)
        
        # Simple contiguous mask
        self.register_buffer(
            "mask",
            create_contiguous_mask(num_branches, num_inputs)
        )
        
        # Learnable thresholds
        self.branch_threshold = nn.Parameter(torch.tensor(threshold))
        self.soma_bias = nn.Parameter(torch.tensor(-1.0))
    
    def forward(self, x: Tensor) -> Tensor:
        """Simple forward pass."""
        # Masked branch computation
        masked_weights = self.weights * self.mask
        branch_activity = torch.matmul(x, masked_weights.t())
        
        # Dendritic spike (soft threshold)
        branch_spikes = torch.sigmoid(
            (branch_activity - self.branch_threshold) * 10.0
        )
        
        # Somatic sum and threshold
        soma_potential = branch_spikes.sum(dim=-1)
        output = torch.relu(soma_potential + self.soma_bias)
        
        return output
