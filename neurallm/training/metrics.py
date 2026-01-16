"""
Metrics for evaluating dendritic networks.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, List, Optional, Any
import numpy as np


def compute_accuracy(outputs: Tensor, targets: Tensor, top_k: int = 1) -> float:
    """
    Compute top-k accuracy.
    
    Args:
        outputs: Model predictions of shape (batch, num_classes)
        targets: Ground truth labels of shape (batch,)
        top_k: Number of top predictions to consider
        
    Returns:
        Accuracy as a float in [0, 1]
    """
    with torch.no_grad():
        batch_size = targets.size(0)
        _, pred = outputs.topk(top_k, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        correct_k = correct[:top_k].reshape(-1).float().sum(0)
        return (correct_k / batch_size).item()


class BranchUtilizationMetric:
    """
    Track branch utilization across training.
    
    Measures:
    1. How often each branch fires (activation rate)
    2. Variance in activation rates (ideally all branches active)
    3. Correlation between branches (ideally low)
    
    Example:
        >>> metric = BranchUtilizationMetric()
        >>> for batch in dataloader:
        ...     outputs, branch_spikes = model(batch, return_branch_info=True)
        ...     metric.update(branch_spikes)
        >>> stats = metric.compute()
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset accumulated statistics."""
        self.total_activations = []
        self.batch_count = 0
    
    def update(self, branch_activations: Tensor):
        """
        Update with a batch of branch activations.
        
        Args:
            branch_activations: Tensor of shape (batch, neurons, branches)
        """
        with torch.no_grad():
            # Compute mean activation per branch across batch and neurons
            # Shape: (branches,)
            mean_act = branch_activations.mean(dim=(0, 1)).cpu().numpy()
            self.total_activations.append(mean_act)
            self.batch_count += 1
    
    def compute(self) -> Dict[str, float]:
        """
        Compute utilization statistics.
        
        Returns:
            Dictionary with utilization metrics
        """
        if not self.total_activations:
            return {}
        
        # Stack all batch statistics
        all_acts = np.stack(self.total_activations, axis=0)  # (num_batches, branches)
        
        # Mean activation per branch across all batches
        mean_per_branch = all_acts.mean(axis=0)
        
        # Activation statistics
        return {
            "mean_branch_activation": float(mean_per_branch.mean()),
            "min_branch_activation": float(mean_per_branch.min()),
            "max_branch_activation": float(mean_per_branch.max()),
            "activation_std": float(mean_per_branch.std()),
            "utilization_ratio": float((mean_per_branch > 0.1).mean()),  # Fraction of active branches
            "dead_branches": int((mean_per_branch < 0.01).sum()),
        }


class SpikeRateMetric:
    """
    Track spike rates (how close to 0 or 1) across layers.
    
    Monitors if spikes are becoming too saturated or too flat.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.spike_rates = []
    
    def update(self, branch_activations: Tensor):
        """Update with branch activations."""
        with torch.no_grad():
            # Count spikes (> 0.5) vs silences
            spikes = (branch_activations > 0.5).float()
            spike_rate = spikes.mean().item()
            
            # Also track how "sharp" the spikes are (close to 0 or 1)
            sharpness = (branch_activations * (1 - branch_activations)).mean().item()
            
            self.spike_rates.append({
                "spike_rate": spike_rate,
                "sharpness": sharpness,
            })
    
    def compute(self) -> Dict[str, float]:
        if not self.spike_rates:
            return {}
        
        return {
            "mean_spike_rate": np.mean([s["spike_rate"] for s in self.spike_rates]),
            "mean_sharpness": np.mean([s["sharpness"] for s in self.spike_rates]),
        }


class GradientMetric:
    """
    Track gradient statistics through dendritic layers.
    
    Useful for debugging gradient flow issues.
    
    Warning: Remember to call remove_hooks() when done to prevent memory leaks.
    """
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.gradients: Dict[str, Dict[str, float]] = {}
        self._hook_handles: List = []
        self._register_hooks()
    
    def _register_hooks(self) -> None:
        """Register backward hooks to capture gradients."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                handle = param.register_hook(
                    lambda grad, n=name: self._save_gradient(n, grad)
                )
                self._hook_handles.append(handle)
    
    def remove_hooks(self) -> None:
        """Remove all registered hooks to prevent memory leaks."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
    
    def __del__(self):
        """Cleanup hooks on deletion."""
        self.remove_hooks()
    
    def _save_gradient(self, name: str, grad: Tensor) -> None:
        self.gradients[name] = {
            "mean": grad.abs().mean().item(),
            "max": grad.abs().max().item(),
            "min": grad.abs().min().item(),
            "norm": grad.norm().item(),
        }
    
    def get_gradient_stats(self) -> Dict[str, Dict[str, float]]:
        """Get gradient statistics for all parameters."""
        return dict(self.gradients)
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary statistics across all parameters."""
        if not self.gradients:
            return {}
        
        all_means = [g["mean"] for g in self.gradients.values()]
        all_norms = [g["norm"] for g in self.gradients.values()]
        
        return {
            "grad_mean_avg": np.mean(all_means),
            "grad_mean_min": np.min(all_means),
            "grad_mean_max": np.max(all_means),
            "grad_norm_avg": np.mean(all_norms),
        }


class MetricLogger:
    """
    Simple metric logger for training.
    
    Example:
        >>> logger = MetricLogger()
        >>> logger.update(loss=0.5, accuracy=0.9)
        >>> print(logger.compute())  # Average over all updates
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.metrics = {}
        self.counts = {}
    
    def update(self, **kwargs):
        """Update metrics with values."""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0
            
            self.metrics[key] += value
            self.counts[key] += 1
    
    def compute(self) -> Dict[str, float]:
        """Compute average of all metrics."""
        return {
            key: self.metrics[key] / self.counts[key]
            for key in self.metrics
        }
    
    def __str__(self) -> str:
        computed = self.compute()
        parts = [f"{k}: {v:.4f}" for k, v in computed.items()]
        return " | ".join(parts)
