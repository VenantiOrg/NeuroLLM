"""
Activation functions for dendritic computation.

These implement the key non-linearities that make dendritic neurons
behave like mixture-of-experts:
1. DendriticSpike: Local threshold at each branch (expert confidence)
2. SomaticGate: Aggregation and final decision at soma
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional


class DendriticSpike(nn.Module):
    """
    Soft step function for dendritic branch threshold.
    
    Implements a differentiable approximation of the all-or-nothing
    "dendritic spike" in biological neurons. When branch input exceeds
    threshold, it "fires" (outputs ~1), otherwise stays silent (~0).
    
    The sharpness parameter controls how step-like the function is:
    - Low sharpness (1-5): Smooth sigmoid, good gradient flow
    - High sharpness (10-50): Sharp transition, more biological
    - Very high (100+): Nearly hard threshold, use at inference
    
    Args:
        threshold: Firing threshold (default: 0.5)
        sharpness: Sigmoid steepness (default: 10.0)
        learnable_threshold: If True, threshold is a learnable parameter
        learnable_sharpness: If True, sharpness is a learnable parameter
        hard_inference: Use hard threshold during inference (faster)
    """
    
    def __init__(
        self,
        threshold: float = 0.5,
        sharpness: float = 10.0,
        learnable_threshold: bool = True,
        learnable_sharpness: bool = False,
        hard_inference: bool = False,
    ):
        super().__init__()
        
        self.hard_inference = hard_inference
        
        if learnable_threshold:
            self.threshold = nn.Parameter(torch.tensor(threshold))
        else:
            self.register_buffer("threshold", torch.tensor(threshold))
            
        if learnable_sharpness:
            # Use log scale for sharpness to keep it positive
            self.log_sharpness = nn.Parameter(torch.log(torch.tensor(sharpness)))
        else:
            self.register_buffer("log_sharpness", torch.log(torch.tensor(sharpness)))
    
    @property
    def sharpness(self) -> Tensor:
        """Get sharpness value (always positive due to exp)."""
        return torch.exp(self.log_sharpness)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Apply dendritic spike function.
        
        Args:
            x: Branch activity of any shape
            
        Returns:
            Spike output in range [0, 1] with same shape
        """
        if self.hard_inference and not self.training:
            # Hard threshold for fast inference
            return (x > self.threshold).float()
        
        # Soft sigmoid spike
        return torch.sigmoid((x - self.threshold) * self.sharpness)
    
    def extra_repr(self) -> str:
        return (
            f"threshold={self.threshold.item():.3f}, "
            f"sharpness={self.sharpness.item():.1f}, "
            f"learnable_threshold={isinstance(self.threshold, nn.Parameter)}"
        )


class SomaticGate(nn.Module):
    """
    Somatic integration and gating function.
    
    The soma receives "spikes" from multiple dendritic branches and
    decides whether to fire based on how many branches are active.
    This implements a soft AND/OR gate over the branches.
    
    Args:
        num_branches: Expected number of input branches
        threshold: Minimum branch count to pass (can be fractional)
        learnable: If True, threshold is learnable
        mode: "sum" (count spikes), "mean" (average), or "max" (any branch)
    """
    
    def __init__(
        self,
        num_branches: int,
        threshold: Optional[float] = None,
        learnable: bool = True,
        mode: str = "sum",
        sharpness: float = 5.0,
    ):
        super().__init__()
        
        self.num_branches = num_branches
        self.mode = mode
        
        # Default threshold: at least 1 branch must fire
        if threshold is None:
            threshold = 1.0 if mode == "sum" else 0.3
        
        if learnable:
            self.threshold = nn.Parameter(torch.tensor(threshold))
        else:
            self.register_buffer("threshold", torch.tensor(threshold))
        
        self.register_buffer("sharpness", torch.tensor(sharpness))
    
    def forward(self, branch_spikes: Tensor) -> Tensor:
        """
        Aggregate branch spikes and apply somatic threshold.
        
        Args:
            branch_spikes: Tensor of shape (..., num_branches) with values in [0, 1]
            
        Returns:
            Soma output of shape (...) with values in [0, 1]
        """
        if self.mode == "sum":
            # Count total spike activity
            soma_input = branch_spikes.sum(dim=-1)
        elif self.mode == "mean":
            # Average spike activity
            soma_input = branch_spikes.mean(dim=-1)
        elif self.mode == "max":
            # Maximum spike (any branch fires -> pass)
            soma_input = branch_spikes.max(dim=-1)[0]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        
        # Soft threshold
        output = torch.sigmoid((soma_input - self.threshold) * self.sharpness)
        
        return output
    
    def extra_repr(self) -> str:
        return (
            f"num_branches={self.num_branches}, "  
            f"threshold={self.threshold.item():.3f}, "
            f"mode={self.mode}"
        )


class GatedDendriticSpike(nn.Module):
    """
    Advanced dendritic spike with learnable soft gating.
    
    This extends DendriticSpike with:
    1. Per-branch learnable gates (attention-like mechanism)
    2. Optional branch-specific thresholds
    3. Competitive inhibition between branches
    
    This makes each branch more like a true "expert" in MoE terminology.
    
    Args:
        num_branches: Number of dendritic branches
        base_threshold: Base threshold for all branches
        competitive: If True, branches compete via softmax normalization
        learnable_gates: If True, learn importance weights per branch
    """
    
    def __init__(
        self,
        num_branches: int,
        base_threshold: float = 0.5,
        sharpness: float = 10.0,
        competitive: bool = False,
        learnable_gates: bool = True,
    ):
        super().__init__()
        
        self.num_branches = num_branches
        self.competitive = competitive
        
        # Per-branch thresholds (all start equal, can diverge during training)
        self.thresholds = nn.Parameter(
            torch.full((num_branches,), base_threshold)
        )
        
        # Per-branch gates (like MoE router scores)
        if learnable_gates:
            self.gates = nn.Parameter(torch.ones(num_branches))
        else:
            self.register_buffer("gates", torch.ones(num_branches))
        
        self.register_buffer("sharpness", torch.tensor(sharpness))
    
    def forward(self, branch_activity: Tensor) -> Tensor:
        """
        Apply gated dendritic spike.
        
        Args:
            branch_activity: Tensor of shape (..., num_branches)
            
        Returns:
            Gated spike output of shape (..., num_branches)
        """
        # Apply per-branch thresholds
        spikes = torch.sigmoid(
            (branch_activity - self.thresholds) * self.sharpness
        )
        
        # Apply gating
        if self.competitive:
            # Softmax competition between branches
            gate_weights = torch.softmax(self.gates, dim=0)
        else:
            # Sigmoid gates (non-competitive, branches are independent)
            gate_weights = torch.sigmoid(self.gates)
        
        return spikes * gate_weights
    
    def get_gate_weights(self) -> Tensor:
        """Get the current gate weights for visualization."""
        if self.competitive:
            return torch.softmax(self.gates, dim=0)
        else:
            return torch.sigmoid(self.gates)


class SpikeWithStraightThrough(torch.autograd.Function):
    """
    Hard spike with straight-through estimator for gradients.
    
    Forward: Hard threshold (0 or 1)
    Backward: Passes gradients as if it were sigmoid
    
    This gives the benefits of hard thresholds during forward pass
    while maintaining gradient flow during training.
    """
    
    @staticmethod
    def forward(ctx, x: Tensor, threshold: Tensor, sharpness: Tensor) -> Tensor:
        ctx.save_for_backward(x, threshold, sharpness)
        return (x > threshold).float()
    
    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, threshold, sharpness = ctx.saved_tensors
        
        # Use sigmoid gradient as surrogate
        sigmoid_out = torch.sigmoid((x - threshold) * sharpness)
        sigmoid_grad = sigmoid_out * (1 - sigmoid_out) * sharpness
        
        grad_x = grad_output * sigmoid_grad
        grad_threshold = -grad_output * sigmoid_grad
        
        return grad_x, grad_threshold, None


def spike_straight_through(
    x: Tensor,
    threshold: Tensor,
    sharpness: float = 10.0,
) -> Tensor:
    """
    Apply hard spike with straight-through gradient.
    
    Args:
        x: Input tensor
        threshold: Spike threshold
        sharpness: Controls surrogate gradient sharpness
        
    Returns:
        Binary spike output (0 or 1) with gradient flow
    """
    sharpness_t = torch.tensor(sharpness, device=x.device)
    return SpikeWithStraightThrough.apply(x, threshold, sharpness_t)
