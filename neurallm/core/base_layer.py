"""
Base class and constants for dendritic layers.

Provides shared functionality for DendriticLayer, DynamicDendriticLayer, etc.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Literal, Tuple, Dict
import math
from abc import ABC, abstractmethod

from neurallm.core.masks import (
    create_contiguous_mask,
    create_random_mask,
    create_overlapping_mask,
    create_learnable_mask,
)


# ============================================================================
# Constants - Extracted magic numbers
# ============================================================================

class DendriticConstants:
    """Configuration constants for dendritic networks."""
    
    # Spike thresholds
    DEFAULT_BRANCH_THRESHOLD: float = 0.5
    DEFAULT_SOMA_THRESHOLD: float = 1.0
    MIN_THRESHOLD: float = 0.2
    MAX_THRESHOLD: float = 0.8
    
    # Sharpness controls sigmoid steepness
    DEFAULT_SPIKE_SHARPNESS: float = 10.0
    DEFAULT_SOMA_SHARPNESS: float = 5.0
    
    # Dynamic layer settings
    DEFAULT_GROW_THRESHOLD: float = 0.8
    DEFAULT_PRUNE_THRESHOLD: float = 0.05
    DEFAULT_EMA_DECAY: float = 0.99
    
    # Attention thresholds
    ATTENTION_SPIKE_THRESHOLD: float = 0.1
    
    # Numerical stability
    EPS: float = 1e-8


# ============================================================================
# Base Class
# ============================================================================

class BaseDendriticLayer(nn.Module, ABC):
    """
    Abstract base class for all dendritic layers.
    
    Provides:
    - Common weight initialization
    - Mask management  
    - Spike computation utilities
    - Standard forward signature
    
    Subclasses must implement:
    - forward()
    - _setup_weights()
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_branches: int = 4,
        mask_type: Literal["contiguous", "random", "overlapping", "learnable"] = "contiguous",
        spike_sharpness: float = DendriticConstants.DEFAULT_SPIKE_SHARPNESS,
        learnable_thresholds: bool = True,
        branch_threshold: float = DendriticConstants.DEFAULT_BRANCH_THRESHOLD,
        soma_threshold: float = DendriticConstants.DEFAULT_SOMA_THRESHOLD,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_branches = num_branches
        self.mask_type = mask_type
        self.learnable_thresholds = learnable_thresholds
        
        # Sharpness controls
        self.register_buffer("spike_sharpness", torch.tensor(spike_sharpness))
        self.register_buffer("soma_sharpness", torch.tensor(DendriticConstants.DEFAULT_SOMA_SHARPNESS))
        
        # Create mask
        self._setup_mask(mask_type)
        
        # Setup thresholds
        self._setup_thresholds(branch_threshold, soma_threshold)
        
        # Setup weights (implemented by subclass)
        self._setup_weights()
        
        # Initialize
        self._init_weights()
    
    def _setup_mask(self, mask_type: str) -> None:
        """Create input partitioning mask."""
        if mask_type == "learnable":
            self.mask = nn.Parameter(
                create_learnable_mask(self.num_branches, self.in_features, "contiguous")
            )
        else:
            mask_fn = {
                "contiguous": create_contiguous_mask,
                "random": create_random_mask,
                "overlapping": create_overlapping_mask,
            }[mask_type]
            self.register_buffer("mask", mask_fn(self.num_branches, self.in_features))
    
    def _setup_thresholds(self, branch_threshold: float, soma_threshold: float) -> None:
        """Setup learnable or fixed thresholds."""
        if self.learnable_thresholds:
            self.branch_thresholds = nn.Parameter(
                torch.full((self.out_features, self.num_branches), branch_threshold)
            )
            self.soma_thresholds = nn.Parameter(
                torch.full((self.out_features,), soma_threshold)
            )
        else:
            self.register_buffer(
                "branch_thresholds",
                torch.full((self.out_features, self.num_branches), branch_threshold)
            )
            self.register_buffer(
                "soma_thresholds",
                torch.full((self.out_features,), soma_threshold)
            )
    
    @abstractmethod
    def _setup_weights(self) -> None:
        """Setup weight parameters. Implemented by subclasses."""
        pass
    
    def _init_weights(self) -> None:
        """Initialize weights with proper scaling for dendritic structure."""
        effective_fan_in = self.in_features / self.num_branches
        std = math.sqrt(2.0 / effective_fan_in)
        
        if hasattr(self, 'branch_weights'):
            nn.init.normal_(self.branch_weights, mean=0.0, std=std)
        if hasattr(self, 'branch_biases'):
            nn.init.zeros_(self.branch_biases)
    
    def _get_effective_mask(self) -> Tensor:
        """Get the effective mask, handling learnable case."""
        if self.mask_type == "learnable":
            return torch.sigmoid(self.mask * 5)
        return self.mask
    
    def _apply_dendritic_spike(self, activity: Tensor) -> Tensor:
        """Apply dendritic spike activation (soft threshold)."""
        return torch.sigmoid(
            (activity - self.branch_thresholds) * self.spike_sharpness
        )
    
    def _apply_somatic_integration(self, branch_spikes: Tensor) -> Tensor:
        """Aggregate branch spikes at soma."""
        soma_potential = branch_spikes.sum(dim=-1)
        return torch.sigmoid(soma_potential - self.soma_thresholds)
    
    def _handle_3d_input(self, x: Tensor) -> Tuple[Tensor, Optional[Tuple[int, int]]]:
        """
        Handle 3D input (batch, seq, features) by reshaping to 2D.
        
        Returns:
            (reshaped_x, original_shape_info)
            original_shape_info is None if input was already 2D
        """
        if x.dim() == 3:
            batch_size, seq_len, _ = x.shape
            return x.view(batch_size * seq_len, self.in_features), (batch_size, seq_len)
        return x, None
    
    def _restore_3d_output(self, output: Tensor, shape_info: Optional[Tuple[int, int]]) -> Tensor:
        """Restore 3D shape if input was 3D."""
        if shape_info is not None:
            batch_size, seq_len = shape_info
            return output.view(batch_size, seq_len, self.out_features)
        return output
    
    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass. Implemented by subclasses."""
        pass
    
    def get_branch_spikes(self, x: Tensor) -> Tensor:
        """Get branch spike patterns (for visualization/analysis)."""
        raise NotImplementedError("Subclass should implement get_branch_spikes")
    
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
            f"  learnable_thresholds={self.learnable_thresholds},\n"
            f"  params={sum(p.numel() for p in self.parameters()):,}\n"
            f")"
        )
