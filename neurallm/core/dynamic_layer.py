"""
Dynamic Dendritic Layer with automatic growing and pruning.

This implements "neurogenesis" - the ability for the network to:
1. Spawn new branches when existing ones are saturated
2. Prune unused branches to save compute
3. Adapt its architecture during training

This is the core of the "self-learning" capability.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Dict, Tuple
import math

from neurallm.core.masks import create_contiguous_mask


class DynamicDendriticLayer(nn.Module):
    """
    A dendritic layer that can grow and prune branches dynamically.
    
    Key features:
    1. Tracks branch utilization over time
    2. Spawns new branches when utilization is high (overload)
    3. Prunes branches when utilization is low (dead branches)
    4. Supports Hebbian-style local learning
    
    Args:
        in_features: Input dimension
        out_features: Output dimension
        initial_branches: Starting number of branches
        max_branches: Maximum branches allowed
        min_branches: Minimum branches to keep
        grow_threshold: Utilization above this spawns new branch (0-1)
        prune_threshold: Utilization below this prunes branch (0-1)
        ema_decay: Exponential moving average decay for utilization tracking
        
    Example:
        >>> layer = DynamicDendriticLayer(512, 256, initial_branches=4, max_branches=16)
        >>> x = torch.randn(32, 512)
        >>> y = layer(x)
        >>> layer.maybe_grow_or_prune()  # Called periodically
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        initial_branches: int = 4,
        max_branches: int = 16,
        min_branches: int = 2,
        grow_threshold: float = 0.8,
        prune_threshold: float = 0.05,
        ema_decay: float = 0.99,
        spike_sharpness: float = 10.0,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.max_branches = max_branches
        self.min_branches = min_branches
        self.grow_threshold = grow_threshold
        self.prune_threshold = prune_threshold
        self.ema_decay = ema_decay
        
        # Current number of active branches
        self.num_branches = initial_branches
        
        # Pre-allocate for max_branches (only use first num_branches)
        # This avoids reallocation when growing
        self.branch_weights = nn.Parameter(
            torch.zeros(out_features, max_branches, in_features)
        )
        self.branch_biases = nn.Parameter(
            torch.zeros(out_features, max_branches)
        )
        self.branch_thresholds = nn.Parameter(
            torch.full((out_features, max_branches), 0.5)
        )
        self.soma_thresholds = nn.Parameter(
            torch.zeros(out_features)
        )
        
        # Initialize active branches
        self._init_branches(0, initial_branches)
        
        # Mask for active branches (1 = active, 0 = inactive)
        self.register_buffer(
            "active_mask",
            torch.cat([
                torch.ones(max_branches)[:initial_branches],
                torch.zeros(max_branches)[initial_branches:]
            ])
        )
        
        # Utilization tracking (EMA of branch activations)
        self.register_buffer(
            "branch_utilization",
            torch.ones(max_branches) * 0.5  # Start at 50%
        )
        
        # Input partition mask
        self.register_buffer(
            "input_mask",
            self._create_adaptive_mask()
        )
        
        # Sharpness
        self.register_buffer("spike_sharpness", torch.tensor(spike_sharpness))
        
        # Stats tracking
        self.total_grows = 0
        self.total_prunes = 0
    
    def _init_branches(self, start_idx: int, end_idx: int):
        """Initialize weights for a range of branches."""
        effective_fan_in = self.in_features / max(1, end_idx - start_idx)
        std = math.sqrt(2.0 / effective_fan_in)
        
        with torch.no_grad():
            self.branch_weights[:, start_idx:end_idx, :].normal_(0, std)
            self.branch_biases[:, start_idx:end_idx].zero_()
            self.branch_thresholds[:, start_idx:end_idx].fill_(0.5)
    
    def _create_adaptive_mask(self) -> Tensor:
        """Create input mask based on current number of branches."""
        base_mask = create_contiguous_mask(self.num_branches, self.in_features)
        # Pad to max_branches
        full_mask = torch.zeros(self.max_branches, self.in_features)
        full_mask[:self.num_branches] = base_mask
        return full_mask
    
    def _update_utilization(self, branch_spikes: Tensor):
        """Update EMA of branch utilization."""
        with torch.no_grad():
            # Average activation per branch across batch and neurons
            current_util = branch_spikes.mean(dim=(0, 1))  # (max_branches,)
            
            # Only update active branches
            active_util = current_util * self.active_mask
            
            # EMA update
            self.branch_utilization = (
                self.ema_decay * self.branch_utilization +
                (1 - self.ema_decay) * active_util
            )
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass with utilization tracking.
        
        Args:
            x: Input tensor of shape (batch, in_features) or (batch, seq, in_features)
            
        Returns:
            Output of shape (batch, out_features) or (batch, seq, out_features)
        """
        # Handle 3D input (batch, seq, features) for sequence models
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, _ = x.shape
            x = x.view(batch_size * seq_len, self.in_features)
        else:
            batch_size = x.shape[0]
        
        # Apply input mask to weights
        masked_weights = self.branch_weights * self.input_mask.unsqueeze(0)
        
        # Also mask out inactive branches
        active_mask_expanded = self.active_mask.view(1, -1, 1)
        masked_weights = masked_weights * active_mask_expanded
        
        # Compute branch activity
        branch_activity = torch.einsum('bi,oni->bon', x, masked_weights)
        branch_activity = branch_activity + self.branch_biases
        
        # Apply dendritic spike
        branch_spikes = torch.sigmoid(
            (branch_activity - self.branch_thresholds) * self.spike_sharpness
        )
        
        # Mask inactive branches
        branch_spikes = branch_spikes * self.active_mask
        
        # Track utilization
        if self.training:
            self._update_utilization(branch_spikes)
        
        # Somatic integration
        soma_potential = branch_spikes.sum(dim=-1)
        output = torch.sigmoid(soma_potential - self.soma_thresholds)
        
        # Restore original shape if 3D input
        if len(original_shape) == 3:
            output = output.view(batch_size, seq_len, self.out_features)
        
        return output
    
    def maybe_grow_or_prune(self) -> Dict[str, int]:
        """
        Check utilization and grow/prune branches as needed.
        
        Call this periodically during training (e.g., every N steps).
        
        Returns:
            Dict with 'grown' and 'pruned' counts
        """
        grown = 0
        pruned = 0
        
        with torch.no_grad():
            active_indices = torch.where(self.active_mask > 0)[0]
            
            # Check for branches to prune (low utilization)
            if len(active_indices) > self.min_branches:
                for idx in active_indices:
                    if self.branch_utilization[idx] < self.prune_threshold:
                        self._prune_branch(idx.item())
                        pruned += 1
                        if len(active_indices) - pruned <= self.min_branches:
                            break
            
            # Check for branches to grow (high utilization average)
            if self.num_branches < self.max_branches:
                active_util = self.branch_utilization[self.active_mask > 0]
                if active_util.mean() > self.grow_threshold:
                    self._grow_branch()
                    grown += 1
        
        self.total_grows += grown
        self.total_prunes += pruned
        
        return {"grown": grown, "pruned": pruned}
    
    def _grow_branch(self):
        """Spawn a new branch."""
        # Find first inactive slot
        inactive = torch.where(self.active_mask == 0)[0]
        if len(inactive) == 0:
            return  # No room
        
        new_idx = inactive[0].item()
        
        # Initialize the new branch
        self._init_branches(new_idx, new_idx + 1)
        
        # Activate it
        self.active_mask[new_idx] = 1
        self.num_branches += 1
        
        # Update input mask
        self.input_mask = self._create_adaptive_mask().to(self.input_mask.device)
        
        # Reset utilization for new branch
        self.branch_utilization[new_idx] = 0.5
    
    def _prune_branch(self, idx: int):
        """Remove a branch."""
        self.active_mask[idx] = 0
        self.num_branches -= 1
        
        # Zero out weights (optional, for cleanliness)
        with torch.no_grad():
            self.branch_weights[:, idx, :].zero_()
            self.branch_biases[:, idx].zero_()
        
        # Update input mask
        self.input_mask = self._create_adaptive_mask().to(self.input_mask.device)
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        with torch.no_grad():
            active_util = self.branch_utilization[self.active_mask > 0]
            
            return {
                "num_branches": self.num_branches,
                "max_branches": self.max_branches,
                "avg_utilization": active_util.mean().item(),
                "min_utilization": active_util.min().item(),
                "max_utilization": active_util.max().item(),
                "total_grows": self.total_grows,
                "total_prunes": self.total_prunes,
            }
    
    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"branches={self.num_branches}/{self.max_branches}"
        )


class HebbianDendriticLayer(DynamicDendriticLayer):
    """
    Dendritic layer with Hebbian-style local learning rules.
    
    "Neurons that fire together, wire together"
    
    In addition to backprop gradients, this layer applies local weight
    updates based on pre/post synaptic activity correlation.
    
    Args:
        hebbian_lr: Learning rate for Hebbian updates
        hebbian_decay: Weight decay to prevent unbounded growth
        ... (inherits DynamicDendriticLayer args)
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hebbian_lr: float = 0.001,
        hebbian_decay: float = 0.0001,
        **kwargs,
    ):
        super().__init__(in_features, out_features, **kwargs)
        
        self.hebbian_lr = hebbian_lr
        self.hebbian_decay = hebbian_decay
        
        # Track last activations for Hebbian update
        self.register_buffer("last_input", None)
        self.register_buffer("last_output", None)
    
    def forward(self, x: Tensor) -> Tensor:
        # Store input for Hebbian learning
        if self.training:
            self.last_input = x.detach()
        
        output = super().forward(x)
        
        if self.training:
            self.last_output = output.detach()
        
        return output
    
    def apply_hebbian_update(self):
        """
        Apply Hebbian weight update.
        
        Call this after the forward pass during training.
        
        Hebbian rule: Δw = η * pre * post
        With decay: w = w * (1 - λ)
        """
        if self.last_input is None or self.last_output is None:
            return
        
        with torch.no_grad():
            # Pre-synaptic activity (input)
            pre = self.last_input  # (batch, in_features)
            
            # Post-synaptic activity (output expanded per branch)
            post = self.last_output  # (batch, out_features)
            
            # For each active branch, correlate with its input subset
            batch_size = pre.shape[0]
            
            for b_idx in range(self.num_branches):
                if self.active_mask[b_idx] == 0:
                    continue
                
                # Get input subset for this branch
                mask = self.input_mask[b_idx]  # (in_features,)
                masked_pre = pre * mask  # (batch, in_features)
                
                # Outer product: correlation between inputs and outputs
                # Shape: (out_features, in_features)
                hebbian_update = torch.einsum('bo,bi->oi', post, masked_pre) / batch_size
                
                # Apply update with learning rate
                self.branch_weights[:, b_idx, :] += self.hebbian_lr * hebbian_update
            
            # Apply weight decay
            self.branch_weights.data *= (1 - self.hebbian_decay)
        
        # Clear stored activations
        self.last_input = None
        self.last_output = None


class SlicedDynamicDendriticLayer(nn.Module):
    """
    Optimized dendritic layer using slicing instead of mask multiplication.
    
    Key improvements over DynamicDendriticLayer:
    1. Uses tensor slicing (efficient) instead of mask multiplication (wasteful FLOPs)
    2. Cross-branch GLU-style gating for multiplicative interactions
    3. Gradient-friendly sharpness cap (max 10.0)
    4. Optional Softmax Top-K branch selection for sparse computation
    
    Args:
        in_features: Input dimension
        out_features: Output dimension
        num_branches: Number of dendritic branches
        use_gating: Enable cross-branch GLU gating (multiplicative interactions)
        use_topk: Enable Top-K sparse branch selection
        topk: Number of branches to select when use_topk=True
        max_sharpness: Maximum spike sharpness (capped at 10.0 for gradient health)
        
    Example:
        >>> layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8, use_gating=True)
        >>> x = torch.randn(32, 512)
        >>> y = layer(x)
    """
    
    MAX_SHARPNESS = 10.0  # Gradient-friendly cap
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_branches: int = 8,
        use_gating: bool = True,
        use_topk: bool = False,
        topk: int = 4,
        spike_sharpness: float = 5.0,
        max_sharpness: float = 10.0,
        learnable_thresholds: bool = True,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_branches = num_branches
        self.use_gating = use_gating
        self.use_topk = use_topk
        self.topk = min(topk, num_branches)
        
        # Validate and cap sharpness
        self.max_sharpness = min(max_sharpness, self.MAX_SHARPNESS)
        
        # Calculate slice sizes for each branch
        assert in_features % num_branches == 0, \
            f"in_features ({in_features}) must be divisible by num_branches ({num_branches})"
        self.slice_size = in_features // num_branches
        
        # Branch weights: each branch processes its slice
        # Shape: (num_branches, out_features, slice_size)
        self.branch_weights = nn.ParameterList([
            nn.Parameter(torch.empty(out_features, self.slice_size))
            for _ in range(num_branches)
        ])
        
        # Branch biases
        self.branch_biases = nn.Parameter(torch.zeros(num_branches, out_features))
        
        # Thresholds
        if learnable_thresholds:
            self.branch_thresholds = nn.Parameter(
                torch.full((num_branches, out_features), 0.5)
            )
            self.soma_thresholds = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_buffer(
                "branch_thresholds", 
                torch.full((num_branches, out_features), 0.5)
            )
            self.register_buffer("soma_thresholds", torch.zeros(out_features))
        
        # Sharpness (clamped)
        self.register_buffer(
            "spike_sharpness", 
            torch.tensor(min(spike_sharpness, self.max_sharpness))
        )
        
        # Cross-branch gating (GLU-style)
        if use_gating:
            # Gate projection: transforms branch outputs to gate signals
            self.gate_proj = nn.Linear(out_features * num_branches, out_features * num_branches)
        
        # Top-K router (optional)
        if use_topk:
            self.router = nn.Linear(in_features, num_branches)
        
        # Soma projection
        self.soma = nn.Linear(out_features * num_branches, out_features)
        
        # Utilization tracking
        self.register_buffer("branch_utilization", torch.ones(num_branches) * 0.5)
        self.register_buffer("ema_decay", torch.tensor(0.99))
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with proper scaling."""
        std = math.sqrt(2.0 / self.slice_size)
        for w in self.branch_weights:
            nn.init.normal_(w, mean=0.0, std=std)
        nn.init.zeros_(self.branch_biases)
        nn.init.xavier_uniform_(self.soma.weight)
        
        if self.use_gating:
            nn.init.xavier_uniform_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)
        
        if self.use_topk:
            nn.init.xavier_uniform_(self.router.weight)
            nn.init.zeros_(self.router.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass with slicing-based computation.
        
        Args:
            x: Input tensor of shape (batch, in_features) or (batch, seq, in_features)
            
        Returns:
            Output of shape (batch, out_features) or (batch, seq, out_features)
        """
        # Handle 3D input
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, _ = x.shape
            x = x.view(batch_size * seq_len, self.in_features)
        else:
            batch_size = x.shape[0]
            seq_len = None
        
        # Compute branch activities using SLICING (efficient!)
        branch_outputs = []
        for i, weight in enumerate(self.branch_weights):
            # Slice input for this branch
            start = i * self.slice_size
            end = start + self.slice_size
            branch_input = x[:, start:end]  # View, no copy!
            
            # Linear transform
            activity = torch.mm(branch_input, weight.T) + self.branch_biases[i]
            
            # Apply dendritic spike (with capped sharpness)
            spike = torch.sigmoid(
                (activity - self.branch_thresholds[i]) * self.spike_sharpness
            )
            branch_outputs.append(spike)
        
        # Stack: (batch, num_branches, out_features)
        branch_stack = torch.stack(branch_outputs, dim=1)
        
        # Top-K selection (optional sparse routing)
        if self.use_topk:
            router_logits = self.router(x)  # (batch, num_branches)
            topk_weights, topk_indices = torch.topk(router_logits, self.topk, dim=-1)
            topk_weights = torch.softmax(topk_weights, dim=-1)
            
            # Create sparse mask
            routing_mask = torch.zeros_like(router_logits)
            routing_mask.scatter_(1, topk_indices, topk_weights)
            
            # Apply mask: (batch, num_branches, 1) * (batch, num_branches, out_features)
            branch_stack = branch_stack * routing_mask.unsqueeze(-1)
        
        # Flatten for gating/soma
        # (batch, num_branches * out_features)
        flat_branches = branch_stack.view(batch_size if seq_len is None else batch_size * seq_len, -1)
        
        # Cross-branch GLU gating (multiplicative interactions)
        if self.use_gating:
            # Gate signal from paired branches
            gate = torch.sigmoid(self.gate_proj(flat_branches))
            flat_branches = flat_branches * gate
        
        # Track utilization
        if self.training:
            with torch.no_grad():
                branch_means = branch_stack.mean(dim=(0, 2))  # (num_branches,)
                self.branch_utilization = (
                    self.ema_decay * self.branch_utilization +
                    (1 - self.ema_decay) * branch_means
                )
        
        # Soma integration
        output = self.soma(flat_branches)
        output = torch.sigmoid(output - self.soma_thresholds)
        
        # Restore shape
        if seq_len is not None:
            output = output.view(batch_size, seq_len, self.out_features)
        
        return output
    
    def set_sharpness(self, sharpness: float):
        """Set spike sharpness (capped at max_sharpness)."""
        clamped = min(sharpness, self.max_sharpness)
        self.spike_sharpness.fill_(clamped)
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        return {
            "num_branches": self.num_branches,
            "avg_utilization": self.branch_utilization.mean().item(),
            "min_utilization": self.branch_utilization.min().item(),
            "max_utilization": self.branch_utilization.max().item(),
            "sharpness": self.spike_sharpness.item(),
            "use_gating": self.use_gating,
            "use_topk": self.use_topk,
        }
    
    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"num_branches={self.num_branches}, "
            f"use_gating={self.use_gating}, "
            f"use_topk={self.use_topk}"
        )
