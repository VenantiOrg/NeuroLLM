"""
Structured Sparsity for NeuroLLM - Lottery Ticket Hypothesis Implementation.

Based on the Lottery Ticket Hypothesis (Frankle & Carlin, 2018) and NVIDIA's
structured sparsity research for Ampere/Hopper GPUs.

Key concepts:
1. **2:4 Sparsity Pattern**: 2 non-zero values per 4 consecutive elements
   - Hardware-accelerated on NVIDIA Tensor Cores
   - Provides 2x compute throughput with 50% memory reduction
   
2. **Magnitude-based Pruning**: Remove weights with smallest absolute values
   - Simple but effective for maintaining accuracy
   - Can be applied gradually during training
   
3. **Structured vs Unstructured**: Structured patterns enable hardware speedups
   - Unstructured: Random sparse patterns (harder to accelerate)
   - Structured: Fixed patterns like 2:4 (GPU-friendly)

Usage:
    # Apply 2:4 sparsity to a weight tensor
    sparse_weight = apply_2_4_sparsity(model.linear.weight)
    
    # Prune a module by magnitude
    magnitude_prune(model.linear, sparsity=0.5)
    
    # Gradual sparsification during training
    scheduler = SparsityScheduler(model, target_sparsity=0.5, warmup_steps=1000)
    for step in range(num_steps):
        scheduler.step()
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, List, Dict, Tuple, Callable
import math


def apply_2_4_sparsity(tensor: Tensor, dim: int = -1) -> Tensor:
    """
    Apply 2:4 structured sparsity pattern to a tensor.
    
    For every 4 consecutive elements along the specified dimension,
    keeps the 2 with largest absolute values and zeros the rest.
    
    Args:
        tensor: Input tensor (typically weight matrix)
        dim: Dimension along which to apply the pattern
        
    Returns:
        Sparse tensor with 2:4 pattern
        
    Example:
        >>> w = torch.tensor([0.1, 0.5, 0.3, 0.8])
        >>> apply_2_4_sparsity(w)
        tensor([0.0, 0.5, 0.0, 0.8])  # Keeps 0.5 and 0.8
    """
    # Move target dimension to last position
    tensor = tensor.transpose(dim, -1).contiguous()
    original_shape = tensor.shape
    
    # Reshape to (..., N/4, 4) for group processing
    *batch_dims, n = original_shape
    if n % 4 != 0:
        # Pad to multiple of 4
        pad_size = 4 - (n % 4)
        tensor = torch.nn.functional.pad(tensor, (0, pad_size))
        n = n + pad_size
        padded = True
    else:
        padded = False
    
    # Reshape to groups of 4
    tensor = tensor.view(*batch_dims, n // 4, 4)
    
    # Find top 2 per group of 4
    abs_vals = tensor.abs()
    _, indices = abs_vals.topk(2, dim=-1)  # (..., n//4, 2)
    
    # Create mask
    mask = torch.zeros_like(tensor)
    mask.scatter_(-1, indices, 1.0)
    
    # Apply mask
    sparse_tensor = tensor * mask
    
    # Reshape back
    sparse_tensor = sparse_tensor.view(*batch_dims, n)
    
    # Remove padding if applied
    if padded:
        sparse_tensor = sparse_tensor[..., :original_shape[-1]]
    
    # Transpose back
    sparse_tensor = sparse_tensor.transpose(dim, -1).contiguous()
    
    return sparse_tensor


def compute_sparsity(tensor: Tensor, eps: float = 1e-8) -> float:
    """
    Compute the sparsity ratio of a tensor.
    
    Args:
        tensor: Input tensor
        eps: Threshold below which values are considered zero
        
    Returns:
        Sparsity ratio (0.0 = dense, 1.0 = all zeros)
    """
    zeros = (tensor.abs() < eps).sum().item()
    total = tensor.numel()
    return zeros / total if total > 0 else 0.0


def magnitude_prune_(module: nn.Module, sparsity: float, 
                     pattern: str = "unstructured") -> Dict[str, float]:
    """
    Prune a module's weights by magnitude (in-place).
    
    Args:
        module: PyTorch module (typically nn.Linear)
        sparsity: Target sparsity ratio (0.0 to 1.0)
        pattern: "unstructured" or "2:4"
        
    Returns:
        Dict with pruning statistics
    """
    if not hasattr(module, 'weight'):
        return {"pruned": False}
    
    weight = module.weight.data
    
    if pattern == "2:4":
        # Apply 2:4 structured sparsity
        module.weight.data = apply_2_4_sparsity(weight)
        actual_sparsity = compute_sparsity(module.weight.data)
    else:
        # Unstructured magnitude pruning
        abs_weight = weight.abs()
        threshold = torch.quantile(abs_weight.flatten(), sparsity)
        mask = abs_weight >= threshold
        module.weight.data = weight * mask
        actual_sparsity = compute_sparsity(module.weight.data)
    
    return {
        "pruned": True,
        "target_sparsity": sparsity,
        "actual_sparsity": actual_sparsity,
        "pattern": pattern,
    }


def get_prunable_layers(model: nn.Module, 
                        layer_types: Tuple = (nn.Linear,)) -> List[Tuple[str, nn.Module]]:
    """
    Get all layers in a model that can be pruned.
    
    Args:
        model: PyTorch model
        layer_types: Tuple of layer types to include
        
    Returns:
        List of (name, module) tuples
    """
    prunable = []
    for name, module in model.named_modules():
        if isinstance(module, layer_types):
            prunable.append((name, module))
    return prunable


class SparsityMask(nn.Module):
    """
    Learnable sparsity mask for gradual pruning.
    
    Applies a differentiable mask during training that can be
    hardened to actual zeros during inference.
    """
    
    def __init__(self, shape: Tuple[int, ...], pattern: str = "unstructured"):
        super().__init__()
        self.pattern = pattern
        self.register_buffer('mask', torch.ones(shape))
        self.register_buffer('scores', torch.zeros(shape))
    
    def update_mask(self, weight: Tensor, sparsity: float):
        """Update mask based on weight magnitudes."""
        if self.pattern == "2:4":
            sparse_weight = apply_2_4_sparsity(weight)
            self.mask = (sparse_weight.abs() > 1e-8).float()
        else:
            threshold = torch.quantile(weight.abs().flatten(), sparsity)
            self.mask = (weight.abs() >= threshold).float()
    
    def forward(self, weight: Tensor) -> Tensor:
        """Apply mask to weight."""
        return weight * self.mask


class SparsityScheduler:
    """
    Scheduler for gradual sparsification during training.
    
    Implements cubic sparsity schedule from the paper:
    "To Prune or Not to Prune" (Zhu & Gupta, 2018)
    
    s_t = s_f + (s_i - s_f) * (1 - (t - t_0) / (n * Δt))^3
    
    Where:
    - s_t: Sparsity at time t
    - s_f: Final sparsity
    - s_i: Initial sparsity (typically 0)
    - t_0: Start step
    - n: Number of pruning steps
    - Δt: Pruning frequency
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_sparsity: float = 0.5,
        initial_sparsity: float = 0.0,
        start_step: int = 0,
        end_step: int = 1000,
        pruning_frequency: int = 100,
        pattern: str = "unstructured",
        exclude_layers: Optional[List[str]] = None,
    ):
        """
        Args:
            model: Model to prune
            target_sparsity: Final sparsity ratio
            initial_sparsity: Starting sparsity (usually 0)
            start_step: Step to begin pruning
            end_step: Step to reach target sparsity
            pruning_frequency: Steps between pruning operations
            pattern: "unstructured" or "2:4"
            exclude_layers: Layer names to skip
        """
        self.model = model
        self.target_sparsity = target_sparsity
        self.initial_sparsity = initial_sparsity
        self.start_step = start_step
        self.end_step = end_step
        self.pruning_frequency = pruning_frequency
        self.pattern = pattern
        self.exclude_layers = exclude_layers or []
        
        self.current_step = 0
        self.current_sparsity = initial_sparsity
        self.prunable_layers = get_prunable_layers(model)
        
        # Filter excluded layers
        self.prunable_layers = [
            (name, mod) for name, mod in self.prunable_layers
            if not any(exc in name for exc in self.exclude_layers)
        ]
    
    def get_current_sparsity(self) -> float:
        """Compute current sparsity level based on schedule."""
        if self.current_step < self.start_step:
            return self.initial_sparsity
        
        if self.current_step >= self.end_step:
            return self.target_sparsity
        
        # Cubic schedule
        progress = (self.current_step - self.start_step) / (self.end_step - self.start_step)
        sparsity = self.target_sparsity + (self.initial_sparsity - self.target_sparsity) * (1 - progress) ** 3
        
        return sparsity
    
    def step(self) -> Optional[Dict]:
        """
        Advance scheduler by one step, optionally pruning.
        
        Returns:
            Pruning stats if pruning occurred, else None
        """
        self.current_step += 1
        
        # Check if this is a pruning step
        if (self.current_step >= self.start_step and 
            self.current_step <= self.end_step and
            (self.current_step - self.start_step) % self.pruning_frequency == 0):
            
            return self.prune()
        
        return None
    
    def prune(self) -> Dict:
        """
        Apply pruning to all prunable layers.
        
        Returns:
            Dict with pruning statistics
        """
        self.current_sparsity = self.get_current_sparsity()
        
        stats = {
            "step": self.current_step,
            "target_sparsity": self.current_sparsity,
            "layers": [],
        }
        
        for name, module in self.prunable_layers:
            layer_stats = magnitude_prune_(module, self.current_sparsity, self.pattern)
            layer_stats["name"] = name
            stats["layers"].append(layer_stats)
        
        # Compute overall statistics
        total_params = 0
        total_zeros = 0
        for name, module in self.prunable_layers:
            if hasattr(module, 'weight'):
                total_params += module.weight.numel()
                total_zeros += (module.weight.abs() < 1e-8).sum().item()
        
        stats["overall_sparsity"] = total_zeros / total_params if total_params > 0 else 0.0
        
        return stats


class PrunedLinear(nn.Module):
    """
    Linear layer with built-in sparsity support.
    
    Maintains a sparse mask that is applied during forward pass.
    Compatible with NVIDIA's 2:4 sparse tensor format for acceleration.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        sparsity: float = 0.0,
        pattern: str = "2:4",
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sparsity = sparsity
        self.pattern = pattern
        
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.register_buffer('mask', torch.ones(out_features, in_features))
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize weights."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
    
    def apply_sparsity(self):
        """Apply sparsity pattern to mask."""
        if self.pattern == "2:4":
            sparse_weight = apply_2_4_sparsity(self.weight.data)
            self.mask = (sparse_weight.abs() > 1e-8).float()
        else:
            abs_weight = self.weight.data.abs()
            threshold = torch.quantile(abs_weight.flatten(), self.sparsity)
            self.mask = (abs_weight >= threshold).float()
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with sparse weights."""
        sparse_weight = self.weight * self.mask
        return torch.nn.functional.linear(x, sparse_weight, self.bias)
    
    def get_sparse_weight(self) -> Tensor:
        """Get the sparse weight tensor."""
        return self.weight * self.mask
    
    def actual_sparsity(self) -> float:
        """Compute actual sparsity of masked weights."""
        return compute_sparsity(self.weight * self.mask)


def convert_to_sparse_model(
    model: nn.Module,
    sparsity: float = 0.5,
    pattern: str = "2:4",
    exclude: Optional[List[str]] = None,
) -> Tuple[nn.Module, Dict]:
    """
    Convert a dense model to sparse by pruning weights.
    
    Args:
        model: PyTorch model
        sparsity: Target sparsity ratio
        pattern: "unstructured" or "2:4"
        exclude: Layer names to exclude
        
    Returns:
        (pruned_model, statistics)
    """
    exclude = exclude or []
    stats = {"layers": [], "total_params": 0, "total_zeros": 0}
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(exc in name for exc in exclude):
                continue
            
            layer_stats = magnitude_prune_(module, sparsity, pattern)
            layer_stats["name"] = name
            stats["layers"].append(layer_stats)
            
            stats["total_params"] += module.weight.numel()
            stats["total_zeros"] += (module.weight.abs() < 1e-8).sum().item()
    
    stats["overall_sparsity"] = (
        stats["total_zeros"] / stats["total_params"]
        if stats["total_params"] > 0 else 0.0
    )
    
    return model, stats


def lottery_ticket_prune(
    model: nn.Module,
    init_state_dict: Dict,
    sparsity: float = 0.9,
    pattern: str = "unstructured",
) -> Tuple[nn.Module, Dict]:
    """
    Lottery Ticket Hypothesis pruning.
    
    Prunes the trained model, then resets weights to initial values
    while keeping the pruning mask. This finds the "winning ticket".
    
    Args:
        model: Trained model
        init_state_dict: State dict from before training
        sparsity: Target sparsity
        pattern: Sparsity pattern
        
    Returns:
        (pruned_model_with_init_weights, statistics)
    """
    # First, prune based on trained weight magnitudes
    masks = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight.data
            if pattern == "2:4":
                sparse_weight = apply_2_4_sparsity(weight)
                mask = (sparse_weight.abs() > 1e-8).float()
            else:
                threshold = torch.quantile(weight.abs().flatten(), sparsity)
                mask = (weight.abs() >= threshold).float()
            masks[name] = mask
    
    # Reset to initial weights
    model.load_state_dict(init_state_dict)
    
    # Apply masks to initial weights
    stats = {"layers": []}
    for name, module in model.named_modules():
        if name in masks and isinstance(module, nn.Linear):
            module.weight.data = module.weight.data * masks[name]
            stats["layers"].append({
                "name": name,
                "sparsity": compute_sparsity(module.weight.data),
            })
    
    return model, stats
