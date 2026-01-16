"""
Biological Dendritic MLP with Self-Selecting Branches.

Key biological principles:
1. NO ROUTER - branches self-select via local activation
2. Dendritic spikes are all-or-nothing
3. Only firing branches contribute to soma
4. Spatial organization - similar neurons cluster together

This saves computation: silent branches don't propagate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple
import math


class DendriticBranch(nn.Module):
    """
    A single dendritic branch that receives specific inputs.
    
    Biological analogy:
    - Receives inputs from specific upstream neurons
    - Has local synapses (weights)
    - Can generate dendritic spike if input matches pattern
    - Silent if input doesn't match
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        spike_threshold: float = 0.0,  # Start at 0 so branches fire readily
        spike_sharpness: float = 5.0,  # Softer spikes at init
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.spike_threshold = spike_threshold
        self.spike_sharpness = spike_sharpness
        
        # Synaptic weights (local to this branch)
        self.synapses = nn.Linear(input_dim, hidden_dim, bias=False)
        
        # Branch-specific bias (threshold modulation)
        self.threshold_bias = nn.Parameter(torch.zeros(1))
        
        # Track utilization for pruning decisions
        self.register_buffer('activation_count', torch.tensor(0.0))
        self.register_buffer('total_count', torch.tensor(0.0))
        
        self._init_weights()
    
    def _init_weights(self):
        # Small initialization for sparse activation
        nn.init.normal_(self.synapses.weight, std=0.02)
    
    def forward(self, x: Tensor, timestep: int = 0) -> Tuple[Tensor, Tensor]:
        """
        Process input and generate dendritic spike if pattern matches.
        
        Args:
            x: Input from upstream (batch, input_dim)
            timestep: Current timestep for STDP timing
            
        Returns:
            (spike_output, did_fire) - output and binary fire indicator
        """
        # Store pre-synaptic input for STDP
        self.last_pre_input = x.detach()
        
        # Local synaptic computation
        activation = self.synapses(x)  # (batch, hidden_dim)
        
        # FIX: Per-dimension spike gating instead of scalar gating
        # Each hidden unit gets its own spike probability based on its activation
        threshold = self.spike_threshold + self.threshold_bias
        
        # Per-dimension spike: each unit decides independently whether to fire
        # This preserves rich representations instead of creating a bottleneck
        spike_prob = torch.sigmoid(
            (activation - threshold) * self.spike_sharpness
        )  # (batch, hidden_dim) - one prob per unit!
        
        # Binary spike decision based on mean (for STDP tracking)
        mean_prob = spike_prob.mean(dim=-1, keepdim=True)
        did_fire = (mean_prob > 0.5).float()
        
        # Track spike timing for STDP
        if did_fire.any():
            self.last_spike_time = timestep
        
        # Output: activation gated by per-dimension spike probability
        # This allows each hidden unit to contribute independently
        spike_output = activation * spike_prob
        
        # Store post-synaptic output for STDP
        self.last_post_output = spike_output.detach()
        
        # Track utilization
        if self.training:
            self.activation_count += did_fire.sum()
            self.total_count += did_fire.numel()
        
        return spike_output, did_fire

    
    @property
    def utilization(self) -> float:
        """How often this branch fires."""
        if self.total_count == 0:
            return 0.5
        return (self.activation_count / self.total_count).item()
    
    def hebbian_update(
        self, 
        pre_activation: Tensor, 
        post_activation: Tensor,
        learning_rate: float = 0.001,
    ):
        """
        Hebbian learning: strengthen synapses that fire together.
        
        "Neurons that fire together, wire together"
        
        Args:
            pre_activation: Input to this branch (batch, input_dim)
            post_activation: Output activation (batch, hidden_dim)
            learning_rate: Learning rate for weight update
        """
        with torch.no_grad():
            # Hebbian rule: Δw = lr * pre * post
            # Average across batch
            pre_mean = pre_activation.mean(dim=0, keepdim=True)  # (1, input_dim)
            post_mean = post_activation.mean(dim=0, keepdim=True)  # (1, hidden_dim)
            
            # Outer product gives weight update
            delta_w = learning_rate * (post_mean.T @ pre_mean)  # (hidden_dim, input_dim)
            
            # Apply update with decay (prevents unbounded growth)
            self.synapses.weight.data *= 0.999  # Small decay
            self.synapses.weight.data += delta_w
    
    def stdp_update(
        self,
        post_spike_time: int,
        learning_rate: float = 0.001,
        tau: float = 20.0,
    ):
        """
        Spike Timing Dependent Plasticity (STDP).
        
        - If pre fires BEFORE post: strengthen (causal, LTP)
        - If pre fires AFTER post: weaken (anti-causal, LTD)
        
        The timing window is exponential with time constant tau.
        
        Args:
            post_spike_time: When the post-synaptic neuron fired
            learning_rate: Base learning rate
            tau: Time constant for STDP window (in timesteps)
        """
        if not hasattr(self, 'last_spike_time') or not hasattr(self, 'last_pre_input'):
            return
        
        with torch.no_grad():
            # Time difference: positive = pre before post (LTP)
            delta_t = post_spike_time - self.last_spike_time
            
            if delta_t > 0:
                # Pre fired before post → Long-Term Potentiation (strengthen)
                # Δw = A+ * exp(-Δt/τ)
                amplitude = learning_rate * math.exp(-delta_t / tau)
                delta_w = amplitude * (self.last_post_output.T @ self.last_pre_input)
                self.synapses.weight.data += delta_w / self.last_pre_input.size(0)
            elif delta_t < 0:
                # Post fired before pre → Long-Term Depression (weaken)
                # Δw = -A- * exp(Δt/τ)
                amplitude = learning_rate * 0.5 * math.exp(delta_t / tau)  # Weaker LTD
                delta_w = amplitude * (self.last_post_output.T @ self.last_pre_input)
                self.synapses.weight.data -= delta_w / self.last_pre_input.size(0)



class BiologicalDendriticMLP(nn.Module):
    """
    MLP with biologically-inspired dendritic branches.
    
    Key features:
    - Multiple branches, each with local synapses
    - Branches self-select via dendritic spikes (no router!)
    - Soma integrates only firing branches
    - Spatial organization: branch index ~ semantic similarity
    
    Args:
        dim: Input/output dimension
        num_branches: Number of dendritic branches (default 128)
        hidden_per_branch: Hidden units per branch
        spike_threshold: Threshold for dendritic spike
        spike_sharpness: Steepness of spike (higher = more binary)
    """
    
    def __init__(
        self,
        dim: int,
        num_branches: int = 16,  # Reduced from 128: each branch now sees 32 dims instead of 4
        hidden_per_branch: int = 64,
        spike_threshold: float = 0.0,
        spike_sharpness: float = 10.0,
        max_branches: int = 64,  # Reduced proportionally
        # Biological features
        nmda_boost: bool = True,        # NMDA supralinear boosting
        nmda_strength: float = 0.5,     # Boost strength
        lateral_inhibition: bool = True, # Winner-take-all between branches
        inhibition_top_k: int = 8,      # Reduced proportionally
        # GNN connections
        use_gnn_connections: bool = False,  # Disabled by default (memory intensive)
        gnn_message_rounds: int = 1,        # Number of message passing rounds
        # Cross-branch gating (GLU-style multiplicative interactions)
        cross_branch_gating: bool = True,   # Enable GLU gating between branches
    ):
        super().__init__()
        self.dim = dim
        self.num_branches = num_branches
        self.hidden_per_branch = hidden_per_branch
        self.max_branches = max_branches
        
        # Biological feature flags
        self.nmda_boost = nmda_boost
        self.nmda_strength = nmda_strength
        self.lateral_inhibition = lateral_inhibition
        self.inhibition_top_k = inhibition_top_k
        
        # GNN connections flags
        self.use_gnn_connections = use_gnn_connections
        self.gnn_message_rounds = gnn_message_rounds
        
        self.current_timestep = 0
        
        # Cross-branch gating
        self.cross_branch_gating = cross_branch_gating
        
        # Input slice size per branch (isolated inputs)
        self.input_per_branch = dim // num_branches
        assert dim % num_branches == 0, f"dim {dim} must be divisible by num_branches {num_branches}"
        
        # Create dendritic branches
        self.branches = nn.ModuleList([
            DendriticBranch(
                input_dim=self.input_per_branch,
                hidden_dim=hidden_per_branch,
                spike_threshold=spike_threshold,
                spike_sharpness=spike_sharpness,
            )
            for _ in range(num_branches)
        ])
        
        # Soma: integrates branch outputs → final output
        # Each branch outputs hidden_per_branch, soma combines to dim
        self.soma = nn.Linear(num_branches * hidden_per_branch, dim)
        
        # Output projection (like axon terminal)
        self.axon = nn.Linear(dim, dim)
        
        # Track which branches fired (for analysis)
        self.last_fire_pattern = None
        
        # Growth/pruning thresholds
        self.grow_threshold = 0.9  # Add branch if avg utilization > this
        self.prune_threshold = 0.05  # Remove branch if utilization < this
        
        # GNN connections between branches (NEW)
        # Learnable adjacency matrix: which branches should communicate
        if use_gnn_connections:
            # Initialize with identity + small random (self-loop + weak connections)
            init_adj = torch.eye(num_branches) + 0.1 * torch.randn(num_branches, num_branches)
            self.branch_adjacency = nn.Parameter(init_adj)
            
            # Message projection: transform branch outputs for message passing
            self.message_proj = nn.Linear(hidden_per_branch, hidden_per_branch)
            
            # Message gate: control how much to incorporate messages
            self.message_gate = nn.Linear(hidden_per_branch * 2, hidden_per_branch)
        
        # Cross-branch gating projection (GLU-style)
        if cross_branch_gating:
            # Projects concatenated branch outputs to gate signals
            total_hidden = num_branches * hidden_per_branch
            self.branch_gate_proj = nn.Linear(total_hidden, total_hidden)
        
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass with self-selecting branches.
        
        Biological features:
        1. Self-selecting branches (dendritic spikes)
        2. NMDA supralinear boosting (when multiple branches agree)
        3. Lateral inhibition (winner-take-all sparsity)
        
        Args:
            x: Input tensor (batch, seq, dim) or (batch, dim)
            
        Returns:
            Output tensor same shape as input
        """
        original_shape = x.shape
        if x.dim() == 3:
            batch, seq, dim = x.shape
            x = x.view(-1, dim)  # Flatten for branch processing
        else:
            batch = x.shape[0]
            seq = None
        
        # Increment timestep for STDP
        self.current_timestep += 1
        
        # Pre-allocate tensors to avoid list memory leaks
        effective_batch = x.shape[0]
        branch_outputs = torch.zeros(
            effective_batch, self.num_branches, self.hidden_per_branch, 
            device=x.device, dtype=x.dtype
        )
        fire_pattern = torch.zeros(
            effective_batch, self.num_branches,
            device=x.device, dtype=x.dtype
        )
        activation_strengths = torch.zeros(self.num_branches, device=x.device)
        
        for i, branch in enumerate(self.branches):
            # Each branch sees its ISOLATED slice of input
            start = i * self.input_per_branch
            end = start + self.input_per_branch
            branch_input = x[..., start:end]
            
            # Branch processes and decides to fire (pass timestep for STDP)
            spike_output, did_fire = branch(branch_input, timestep=self.current_timestep)
            
            # Store in pre-allocated tensors (no list append)
            branch_outputs[:, i, :] = spike_output
            fire_pattern[:, i] = did_fire.squeeze(-1)
            activation_strengths[i] = spike_output.abs().mean()
        
        # Store fire pattern for analysis (DETACHED to prevent memory leak)
        self.last_fire_pattern = fire_pattern.detach()
        
        # ========== LATERAL INHIBITION ==========
        # Nearby branches inhibit each other (winner-take-all)
        if self.lateral_inhibition:
            # activation_strengths is already a tensor
            k = min(self.inhibition_top_k, self.num_branches)
            top_k_values, top_k_indices = torch.topk(activation_strengths, k)
            
            # Create inhibition mask (suppress non-winners)
            inhibition_mask = torch.zeros(self.num_branches, device=x.device)
            inhibition_mask[top_k_indices] = 1.0
            
            # Apply inhibition to all branches at once (vectorized, no loop)
            # Expand mask to match branch_outputs shape: (1, num_branches, 1)
            mask_expanded = inhibition_mask.view(1, -1, 1)
            # Winners keep full output, losers get suppressed to 0.1x
            branch_outputs = branch_outputs * (mask_expanded * 0.9 + 0.1)
        
        # ========== GNN MESSAGE PASSING (NEW) ==========
        # Branches exchange information with their neighbors in the graph
        if self.use_gnn_connections:
            for _ in range(self.gnn_message_rounds):
                # branch_outputs is already (batch, num_branches, hidden_per_branch)
                stacked = branch_outputs
                
                # Normalize adjacency for message aggregation
                adj_weights = torch.softmax(self.branch_adjacency, dim=-1)
                
                # Project for message passing
                messages = self.message_proj(stacked)
                
                # Aggregate messages from neighbors
                aggregated = torch.einsum('...jh,ij->...ih', messages, adj_weights)
                
                # Gate: control how much to incorporate neighbor messages
                gate_input = torch.cat([stacked, aggregated], dim=-1)
                gate = torch.sigmoid(self.message_gate(gate_input))
                
                # Update branch outputs with gated messages (no list conversion)
                branch_outputs = gate * aggregated + (1 - gate) * stacked
        
        # ========== CROSS-BRANCH GLU GATING ==========
        # Multiplicative interactions between branches (GLU-style)
        if self.cross_branch_gating:
            # Flatten: (batch, num_branches * hidden)
            flat = branch_outputs.view(effective_batch, -1)
            # Gate signal
            gate = torch.sigmoid(self.branch_gate_proj(flat))
            # Apply multiplicative gating
            flat = flat * gate
            # Reshape back: (batch, num_branches, hidden)
            branch_outputs = flat.view(effective_batch, self.num_branches, self.hidden_per_branch)
        
        # Soma integration: combine all branch outputs
        # Reshape from (batch, num_branches, hidden) to (batch, num_branches * hidden)
        combined = branch_outputs.view(effective_batch, -1)
        
        # ========== NMDA SUPRALINEAR BOOSTING ==========
        # When multiple branches co-activate, boost the signal
        num_active = (self.last_fire_pattern > 0.5).float().sum(dim=-1, keepdim=True)
        
        if self.nmda_boost:
            # NMDA-like supralinear summation
            # Boost multiplier increases with number of active branches
            nmda_multiplier = 1.0 + self.nmda_strength * torch.log1p(num_active / 10.0)
            combined = combined * nmda_multiplier
        
        # Soma processes combined input
        soma_output = self.soma(combined)
        soma_output = F.silu(soma_output)  # Non-linearity at soma
        
        # Axon output
        output = self.axon(soma_output)
        
        # Restore shape
        if seq is not None:
            output = output.view(batch, seq, -1)
        
        return output
    
    def get_active_branches(self) -> List[int]:
        """Get indices of branches that fired in last forward pass."""
        if self.last_fire_pattern is None:
            return []
        # Mean across batch, threshold at 0.5
        mean_fire = self.last_fire_pattern.mean(dim=0)
        return (mean_fire > 0.5).nonzero().squeeze(-1).tolist()
    
    def get_branch_utilization(self) -> Dict[int, float]:
        """Get utilization of each branch."""
        return {i: branch.utilization for i, branch in enumerate(self.branches)}
    
    def count_active_branches(self) -> int:
        """Count branches that fired in last pass."""
        if self.last_fire_pattern is None:
            return 0
        return (self.last_fire_pattern.mean(dim=0) > 0.5).sum().item()
    
    def add_branch(self) -> int:
        """
        Neurogenesis: Add a new dendritic branch.
        
        Returns:
            Index of new branch
        """
        if self.num_branches >= self.max_branches:
            return -1
        
        new_branch = DendriticBranch(
            input_dim=self.input_per_branch,
            hidden_dim=self.hidden_per_branch,
            spike_threshold=0.0,
            spike_sharpness=5.0,
        )
        
        # Move to same device
        device = next(self.parameters()).device
        new_branch = new_branch.to(device)
        
        self.branches.append(new_branch)
        self.num_branches += 1
        
        # Expand soma to handle new branch
        self._expand_soma()
        
        return self.num_branches - 1
    
    def prune_branch(self, branch_idx: int) -> bool:
        """
        Remove an underutilized branch.
        
        Args:
            branch_idx: Index of branch to prune
            
        Returns:
            True if pruned, False if not allowed
        """
        if self.num_branches <= 8:  # Minimum branches
            return False
        
        if branch_idx >= len(self.branches):
            return False
        
        del self.branches[branch_idx]
        self.num_branches -= 1
        
        # Shrink soma
        self._shrink_soma(branch_idx)
        
        return True
    
    def _expand_soma(self):
        """Expand soma to handle additional branch."""
        old_soma = self.soma
        new_input_dim = self.num_branches * self.hidden_per_branch
        
        self.soma = nn.Linear(new_input_dim, self.dim)
        
        # Copy old weights
        with torch.no_grad():
            old_size = old_soma.weight.shape[1]
            self.soma.weight[:, :old_size] = old_soma.weight
            self.soma.bias[:] = old_soma.bias
    
    def _shrink_soma(self, removed_idx: int):
        """Shrink soma after branch removal."""
        old_soma = self.soma
        new_input_dim = self.num_branches * self.hidden_per_branch
        
        self.soma = nn.Linear(new_input_dim, self.dim)
        
        # Copy weights, skipping removed branch
        with torch.no_grad():
            old_w = old_soma.weight
            old_start = removed_idx * self.hidden_per_branch
            old_end = old_start + self.hidden_per_branch
            
            # Copy before removed
            self.soma.weight[:, :old_start] = old_w[:, :old_start]
            # Copy after removed
            self.soma.weight[:, old_start:] = old_w[:, old_end:]
            self.soma.bias[:] = old_soma.bias
    
    def maybe_grow_or_prune(self) -> Dict[str, int]:
        """
        Check utilization and grow/prune branches.
        
        Returns:
            Stats dict with grown/pruned counts
        """
        stats = {"grown": 0, "pruned": 0}
        
        utilizations = self.get_branch_utilization()
        avg_util = sum(utilizations.values()) / len(utilizations)
        
        # Grow if high average utilization
        if avg_util > self.grow_threshold and self.num_branches < self.max_branches:
            idx = self.add_branch()
            if idx >= 0:
                stats["grown"] = 1
        
        # Prune underutilized branches
        for idx in sorted(utilizations.keys(), reverse=True):
            if utilizations[idx] < self.prune_threshold:
                if self.prune_branch(idx):
                    stats["pruned"] += 1
                    break  # One at a time
        
        return stats
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        utils = self.get_branch_utilization()
        return {
            "num_branches": self.num_branches,
            "active_branches": self.count_active_branches(),
            "avg_utilization": sum(utils.values()) / len(utils) if utils else 0,
            "min_utilization": min(utils.values()) if utils else 0,
            "max_utilization": max(utils.values()) if utils else 0,
        }
    
    def reset_stats(self):
        """
        Reset activation counters to prevent unbounded memory growth.
        
        Call this at the start of each epoch to get fresh utilization stats.
        """
        for branch in self.branches:
            if hasattr(branch, 'activation_count'):
                branch.activation_count.zero_()
            if hasattr(branch, 'total_count'):
                branch.total_count.zero_()
        self.current_timestep = 0


class SpatiallyOrganizedBrain(nn.Module):
    """
    Brain with spatial organization - similar neurons cluster together.
    
    Like visual cortex where nearby neurons respond to similar features.
    Neurons are organized in a 3D grid, with position ~ embedding.
    
    Args:
        dim: Hidden dimension
        grid_size: Size of 3D grid (neurons = grid_size^3)
        branches_per_neuron: Branches per neuron
    """
    
    def __init__(
        self,
        dim: int,
        grid_size: int = 8,  # 8x8x8 = 512 "neurons"
        branches_per_neuron: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.grid_size = grid_size
        self.num_neurons = grid_size ** 3
        self.branches_per_neuron = branches_per_neuron
        
        # Create 3D grid of neurons
        # Each "neuron" is a BiologicalDendriticMLP
        self.neurons = nn.ModuleList([
            BiologicalDendriticMLP(
                dim=dim,
                num_branches=branches_per_neuron,
                hidden_per_branch=dim // branches_per_neuron,
            )
            for _ in range(self.num_neurons)
        ])
        
        # Position embeddings for each neuron (learnable 3D coordinates)
        self.neuron_positions = nn.Parameter(
            self._init_grid_positions()
        )
        
        # Input router based on similarity to neuron positions
        self.input_proj = nn.Linear(dim, 3)  # Project input to 3D space
        
    def _init_grid_positions(self) -> Tensor:
        """Initialize neurons in a 3D grid."""
        positions = []
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                for z in range(self.grid_size):
                    # Normalize to [-1, 1]
                    pos = [
                        (x / (self.grid_size - 1)) * 2 - 1,
                        (y / (self.grid_size - 1)) * 2 - 1,
                        (z / (self.grid_size - 1)) * 2 - 1,
                    ]
                    positions.append(pos)
        return torch.tensor(positions, dtype=torch.float32)
    
    def forward(self, x: Tensor, top_k: int = 8) -> Tensor:
        """
        Process input through spatially organized brain.
        
        1. Project input to 3D space
        2. Find nearest neurons (spatial locality)
        3. Only those neurons process (sparse!)
        4. Combine outputs
        """
        batch = x.shape[0]
        
        # Project input to 3D coordinate
        input_position = self.input_proj(x.mean(dim=-2) if x.dim() == 3 else x)
        
        # Find nearest neurons (spatial clustering)
        distances = torch.cdist(
            input_position.unsqueeze(1),  # (batch, 1, 3)
            self.neuron_positions.unsqueeze(0),  # (1, neurons, 3)
        ).squeeze(1)  # (batch, neurons)
        
        # Select top-K nearest neurons
        _, nearest_indices = distances.topk(top_k, largest=False)
        
        # Process through nearest neurons only (SPARSE!)
        outputs = []
        for b in range(batch):
            batch_out = torch.zeros_like(x[b])
            for neuron_idx in nearest_indices[b]:
                neuron_out = self.neurons[neuron_idx](x[b:b+1])
                batch_out += neuron_out.squeeze(0)
            outputs.append(batch_out / top_k)  # Average
        
        return torch.stack(outputs)
