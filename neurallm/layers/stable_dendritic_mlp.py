"""
StableDendriticMLP: Numerically stable dendritic MLP with SwiGLU-style gating.

Key insight: Use dendritic branches for GATING (0-1 is appropriate for gates)
while using standard linear layers for VALUE projection. This maintains
gradient flow while keeping the dendritic computation.

Architecture:
    gate = DendriticGate(x)  # Sparse 0-1 gates from dendritic branches
    value = SiLU(Linear(x))  # Standard value projection
    hidden = gate * value    # Gated activation
    output = Linear(hidden)  # Output projection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict
import math


class DendriticGateLayer(nn.Module):
    """
    Dendritic layer optimized for gating with dynamic grow/prune.
    
    Each output neuron has multiple dendritic branches. Each branch:
    1. Receives a subset of input features (via mask)
    2. Computes a weighted sum + bias
    3. Applies a soft threshold (sigmoid) to produce a gate value
    
    The branch gates are aggregated to form the final gate for each neuron.
    
    Args:
        in_features: Input dimension
        out_features: Output dimension (number of gates)
        num_branches: Initial number of branches per neuron
        max_branches: Maximum branches (for growth)
        spike_sharpness: Sharpness of the gating sigmoid (lower = softer)
        grow_threshold: Utilization above this spawns new branch
        prune_threshold: Utilization below this prunes branch
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_branches: int = 4,
        max_branches: int = 16,
        min_branches: int = 2,
        spike_sharpness: float = 5.0,  # Softer than original 10.0
        grow_threshold: float = 0.55,  # Trigger growth when branches are well-utilized
        prune_threshold: float = 0.3,  # Prune underused branches
        ema_decay: float = 0.9,        # Faster response (was 0.99)
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_branches = num_branches
        self.max_branches = max_branches
        self.min_branches = min_branches
        self.grow_threshold = grow_threshold
        self.prune_threshold = prune_threshold
        self.ema_decay = ema_decay
        
        # Branch parameters - pre-allocate for max_branches
        # Each branch: (out_features, in_features // num_branches)
        branch_in = in_features // num_branches
        
        self.branch_proj = nn.Parameter(
            torch.zeros(max_branches, out_features, branch_in)
        )
        self.branch_bias = nn.Parameter(
            torch.zeros(max_branches, out_features)
        )
        self.branch_threshold = nn.Parameter(
            torch.zeros(max_branches, out_features)
        )
        
        # Aggregation weights (how much each branch contributes)
        self.branch_weights = nn.Parameter(
            torch.ones(max_branches, out_features) / num_branches
        )
        
        # Initialize active branches
        self._init_branches(0, num_branches)
        
        # Active mask
        active = torch.zeros(max_branches)
        active[:num_branches] = 1.0
        self.register_buffer("active_mask", active)
        
        # Utilization tracking
        self.register_buffer(
            "branch_utilization",
            torch.ones(max_branches) * 0.5
        )
        
        # Spike sharpness
        self.register_buffer("spike_sharpness", torch.tensor(spike_sharpness))
        
        # Stats
        self.total_grows = 0
        self.total_prunes = 0
        self._branch_in = branch_in
    
    def _init_branches(self, start: int, end: int):
        """Initialize a range of branches with proper scaling."""
        fan_in = self.in_features // max(1, end - start)
        std = math.sqrt(2.0 / fan_in)
        
        with torch.no_grad():
            self.branch_proj[start:end].normal_(0, std)
            self.branch_bias[start:end].zero_()
            # Initialize thresholds to negative value to bias activations higher
            # This makes new branches start with high utilization
            self.branch_threshold[start:end].fill_(-1.0)
    
    def _get_branch_input(self, x: Tensor, branch_idx: int) -> Tensor:
        """Get the input slice for a specific branch.
        
        Uses modulo to wrap around when branch count exceeds initial.
        New branches reuse input regions (biologically plausible).
        """
        # Number of input slices based on initial configuration
        num_slices = self.in_features // self._branch_in
        slice_idx = branch_idx % num_slices
        start = slice_idx * self._branch_in
        end = start + self._branch_in
        return x[..., start:end]
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass computing dendritic gates.
        
        Args:
            x: Input (batch, ..., in_features)
            
        Returns:
            gates: (batch, ..., out_features) values in [0, 1]
        """
        original_shape = x.shape[:-1]
        x_flat = x.view(-1, self.in_features)  # (N, in_features)
        
        batch_size = x_flat.shape[0]
        device = x_flat.device
        
        # Compute each branch's contribution
        gate_accum = torch.zeros(batch_size, self.out_features, device=device)
        weight_accum = torch.zeros(self.out_features, device=device)
        
        branch_activations = []
        
        for b in range(self.max_branches):
            if self.active_mask[b] < 0.5:
                continue
            
            # Get branch input slice
            branch_x = self._get_branch_input(x_flat, b)  # (N, branch_in)
            
            # Branch computation
            # branch_proj[b]: (out_features, branch_in)
            branch_out = F.linear(branch_x, self.branch_proj[b], self.branch_bias[b])
            
            # Soft thresholding (gate activation)
            branch_gate = torch.sigmoid(
                (branch_out - self.branch_threshold[b]) * self.spike_sharpness
            )
            
            # Track for utilization
            branch_activations.append((b, branch_gate.mean().item()))
            
            # Weighted contribution
            gate_accum += branch_gate * self.branch_weights[b]
            weight_accum += self.branch_weights[b]
        
        # Normalize by total weight
        gates = gate_accum / (weight_accum.unsqueeze(0) + 1e-8)
        
        # Update utilization during training
        if self.training and len(branch_activations) > 0:
            self._update_utilization(branch_activations)
        
        # Restore shape
        gates = gates.view(*original_shape, self.out_features)
        
        return gates
    
    def _update_utilization(self, activations: list):
        """Update EMA of branch utilization."""
        with torch.no_grad():
            for idx, act in activations:
                if idx < self.max_branches and self.active_mask[idx] > 0.5:
                    self.branch_utilization[idx] = (
                        self.ema_decay * self.branch_utilization[idx] +
                        (1 - self.ema_decay) * act
                    )
    
    def maybe_grow_or_prune(self) -> Dict[str, int]:
        """
        Check utilization and grow/prune branches.
        Call periodically during training.
        
        Returns:
            Dict with 'grown' and 'pruned' counts
        """
        grown = 0
        pruned = 0
        
        with torch.no_grad():
            # Find active branches
            active_indices = [i for i in range(self.max_branches) 
                            if self.active_mask[i] > 0.5]
            
            # Check for pruning (low utilization)
            if len(active_indices) > self.min_branches:
                for idx in active_indices:
                    if self.branch_utilization[idx] < self.prune_threshold:
                        self.active_mask[idx] = 0.0
                        pruned += 1
                        self.total_prunes += 1
                        if len(active_indices) - pruned <= self.min_branches:
                            break
            
            # Check for growing (high average utilization)
            avg_util = self.branch_utilization[self.active_mask > 0.5].mean()
            # print(f"DEBUG: avg_util={avg_util:.4f}, threshold={self.grow_threshold}")
            if avg_util > self.grow_threshold and self.num_branches < self.max_branches:
                # Find first inactive slot
                for idx in range(self.max_branches):
                    if self.active_mask[idx] < 0.5:
                        self._init_branches(idx, idx + 1)
                        self.active_mask[idx] = 1.0
                        self.branch_utilization[idx] = 0.5
                        grown += 1
                        self.total_grows += 1
                        break

            self.num_branches = int(self.active_mask.sum().item())
        
        return {"grown": grown, "pruned": pruned}
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        active = self.active_mask > 0.5
        return {
            "num_branches": int(active.sum().item()),
            "avg_utilization": self.branch_utilization[active].mean().item() if active.any() else 0,
            "total_grows": self.total_grows,
            "total_prunes": self.total_prunes,
        }


class StableDendriticMLP(nn.Module):
    """
    Numerically stable dendritic MLP using SwiGLU-style gating.
    
    This combines:
    - Dendritic computation for GATING (biological, sparse)
    - Linear layers for VALUE projection (stable gradients)
    
    Architecture:
        gate = DendriticGateLayer(x)  # 0-1 gates from dendritic branches
        value = SiLU(Linear(x))       # Standard value path
        hidden = gate * value         # Gated activation
        output = Linear(hidden)       # Output projection
    
    Args:
        dim: Input/output dimension
        hidden_dim: Hidden dimension (default: 4 * dim)
        num_branches: Dendritic branches for gating
        max_branches: Maximum branches for growth
        dynamic: Enable dynamic grow/prune
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        num_branches: int = 4,
        max_branches: int = 16,
        dynamic: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        hidden_dim = hidden_dim or dim * 4
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.dynamic = dynamic
        
        # Dendritic gating path
        self.gate = DendriticGateLayer(
            in_features=dim,
            out_features=hidden_dim,
            num_branches=num_branches,
            max_branches=max_branches,
        )
        
        # Value projection (standard linear for stability)
        self.value_proj = nn.Linear(dim, hidden_dim, bias=False)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_dim, dim, bias=False)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input (batch, ..., dim)
            
        Returns:
            Output (batch, ..., dim)
        """
        # Dendritic gate (0-1)
        gate = self.gate(x)
        
        # Value path with SiLU activation
        value = F.silu(self.value_proj(x))
        
        # Gated activation
        hidden = gate * value
        hidden = self.dropout(hidden)
        
        # Output projection
        output = self.out_proj(hidden)
        
        return output
    
    def maybe_grow_or_prune(self) -> Dict:
        """Trigger dynamic grow/prune."""
        if not self.dynamic:
            return {}
        return self.gate.maybe_grow_or_prune()
    
    def get_stats(self) -> Dict:
        """Get MLP statistics."""
        return self.gate.get_stats()
