"""
Neuromodulation System for Brain-Like Learning.

Implements global neuromodulators that affect learning across the entire network:
1. Dopamine - Reward prediction error, modulates learning rate
2. Serotonin - Exploration vs exploitation balance
3. Norepinephrine - Attention/arousal level

Reference: 
- Schultz (1997) - Dopamine neurons and reward prediction
- Doya (2002) - Metalearning and neuromodulation
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, Optional, Tuple
import math


class NeuromodulationSystem(nn.Module):
    """
    Global neuromodulation system affecting learning.
    
    The brain uses neuromodulators to:
    - Signal reward/punishment (dopamine)
    - Balance exploration vs exploitation (serotonin)
    - Modulate attention/arousal (norepinephrine)
    
    This module computes these signals and provides
    multipliers for learning rate and exploration.
    
    Args:
        dim: Hidden dimension for learned components
        baseline_lr: Base learning rate to modulate
        decay_rate: How fast neuromodulator levels decay
    """
    
    def __init__(
        self,
        dim: int = 512,
        baseline_lr: float = 1e-4,
        decay_rate: float = 0.9,
    ):
        super().__init__()
        self.dim = dim
        self.baseline_lr = baseline_lr
        self.decay_rate = decay_rate
        
        # Current neuromodulator levels (0-1 range)
        self.register_buffer('dopamine', torch.tensor(0.5))
        self.register_buffer('serotonin', torch.tensor(0.5))
        self.register_buffer('norepinephrine', torch.tensor(0.5))
        
        # Prediction network for expected reward
        self.reward_predictor = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
        )
        
        # Running average of loss for surprise detection
        self.register_buffer('avg_loss', torch.tensor(1.0))
        self.register_buffer('avg_reward', torch.tensor(0.0))
        
        # History for tracking
        self.history = {
            'dopamine': [],
            'serotonin': [],
            'norepinephrine': [],
            'effective_lr': [],
        }
    
    def compute_dopamine(
        self,
        reward: float,
        predicted_reward: Optional[float] = None,
    ) -> Tensor:
        """
        Compute dopamine based on reward prediction error.
        
        Dopamine spikes when reward > expected (positive surprise)
        Dopamine dips when reward < expected (negative surprise)
        
        Args:
            reward: Actual reward received
            predicted_reward: Expected reward (uses running avg if None)
            
        Returns:
            Dopamine level (0-1)
        """
        if predicted_reward is None:
            predicted_reward = self.avg_reward.item()
        
        # Reward prediction error
        rpe = reward - predicted_reward
        
        # Dopamine: sigmoid of RPE (bounded 0-1)
        # Positive RPE → high dopamine, negative → low
        dopamine = torch.sigmoid(torch.tensor(rpe * 2.0))
        
        # Update running average
        self.avg_reward = 0.9 * self.avg_reward + 0.1 * reward
        
        return dopamine
    
    def compute_serotonin(
        self,
        loss: float,
        success_rate: Optional[float] = None,
    ) -> Tensor:
        """
        Compute serotonin for exploration vs exploitation.
        
        High serotonin → more exploitation (confident)
        Low serotonin → more exploration (uncertain)
        
        Args:
            loss: Current loss value
            success_rate: Recent success rate (0-1)
            
        Returns:
            Serotonin level (0-1)
        """
        # Surprise: how different is current loss from average?
        surprise = abs(loss - self.avg_loss.item()) / (self.avg_loss.item() + 1e-6)
        
        # High surprise → low serotonin (explore more)
        # Low surprise → high serotonin (exploit)
        serotonin = torch.sigmoid(torch.tensor(-surprise + 0.5))
        
        if success_rate is not None:
            # High success → high serotonin
            serotonin = 0.7 * serotonin + 0.3 * success_rate
        
        # Update running average
        self.avg_loss = 0.95 * self.avg_loss + 0.05 * loss
        
        return serotonin
    
    def compute_norepinephrine(
        self,
        loss: float,
        attention_needed: Optional[float] = None,
    ) -> Tensor:
        """
        Compute norepinephrine for attention/arousal.
        
        High norepinephrine → increased attention, sharper gradients
        Low norepinephrine → relaxed state
        
        Args:
            loss: Current loss value
            attention_needed: External signal for attention (0-1)
            
        Returns:
            Norepinephrine level (0-1)
        """
        # Loss spike → attention spike
        loss_ratio = loss / (self.avg_loss.item() + 1e-6)
        
        # High loss ratio → high norepinephrine
        norepinephrine = torch.sigmoid(torch.tensor(loss_ratio - 1.0))
        
        if attention_needed is not None:
            norepinephrine = 0.5 * norepinephrine + 0.5 * attention_needed
        
        return norepinephrine
    
    def update(
        self,
        loss: float,
        reward: float = 0.0,
        success_rate: Optional[float] = None,
        hidden_state: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """
        Update all neuromodulator levels.
        
        Call this after each training step.
        
        Args:
            loss: Current loss value
            reward: Reward signal (e.g., 1 for correct, 0 for incorrect)
            success_rate: Recent success rate
            hidden_state: Hidden state for reward prediction
            
        Returns:
            Dict with current modulator levels
        """
        # Compute predicted reward if we have hidden state
        predicted_reward = None
        if hidden_state is not None:
            with torch.no_grad():
                if hidden_state.dim() > 1:
                    hidden_state = hidden_state.mean(dim=list(range(hidden_state.dim() - 1)))
                predicted_reward = self.reward_predictor(hidden_state).item()
        
        # Update each neuromodulator
        new_dopamine = self.compute_dopamine(reward, predicted_reward)
        new_serotonin = self.compute_serotonin(loss, success_rate)
        new_norepinephrine = self.compute_norepinephrine(loss)
        
        # Smooth update with decay
        self.dopamine = self.decay_rate * self.dopamine + (1 - self.decay_rate) * new_dopamine
        self.serotonin = self.decay_rate * self.serotonin + (1 - self.decay_rate) * new_serotonin
        self.norepinephrine = self.decay_rate * self.norepinephrine + (1 - self.decay_rate) * new_norepinephrine
        
        # Record history
        effective_lr = self.get_effective_learning_rate()
        self.history['dopamine'].append(self.dopamine.item())
        self.history['serotonin'].append(self.serotonin.item())
        self.history['norepinephrine'].append(self.norepinephrine.item())
        self.history['effective_lr'].append(effective_lr)
        
        return {
            'dopamine': self.dopamine.item(),
            'serotonin': self.serotonin.item(),
            'norepinephrine': self.norepinephrine.item(),
            'effective_lr': effective_lr,
        }
    
    def get_effective_learning_rate(self) -> float:
        """
        Compute modulated learning rate.
        
        High dopamine + high norepinephrine → higher LR
        Low dopamine → lower LR (don't learn from mistakes too fast)
        
        Returns:
            Modulated learning rate
        """
        # Dopamine boosts learning on success
        dopamine_factor = 0.5 + self.dopamine.item()  # 0.5-1.5x
        
        # Norepinephrine sharpens learning
        norepinephrine_factor = 0.7 + 0.6 * self.norepinephrine.item()  # 0.7-1.3x
        
        return self.baseline_lr * dopamine_factor * norepinephrine_factor
    
    def get_exploration_rate(self) -> float:
        """
        Compute exploration rate for sampling.
        
        Low serotonin → more exploration (higher temperature)
        High serotonin → more exploitation (lower temperature)
        
        Returns:
            Temperature for sampling (0.5-2.0)
        """
        # Inverse relationship: low serotonin = high exploration
        return 0.5 + 1.5 * (1 - self.serotonin.item())
    
    def get_attention_mask(self, seq_len: int) -> Tensor:
        """
        Generate attention mask based on arousal level.
        
        High norepinephrine → sharper attention (focus on recent)
        Low norepinephrine → broader attention
        
        Args:
            seq_len: Sequence length
            
        Returns:
            Attention bias mask (seq_len, seq_len)
        """
        # Create position-based decay
        positions = torch.arange(seq_len).float()
        distance = positions.unsqueeze(0) - positions.unsqueeze(1)
        
        # Sharper decay with higher norepinephrine
        decay_rate = 0.1 + 0.3 * self.norepinephrine.item()
        mask = torch.exp(-decay_rate * distance.abs())
        
        return mask
    
    def reset(self):
        """Reset neuromodulator levels to baseline."""
        self.dopamine.fill_(0.5)
        self.serotonin.fill_(0.5)
        self.norepinephrine.fill_(0.5)
        self.avg_loss.fill_(1.0)
        self.avg_reward.fill_(0.0)
        self.history = {k: [] for k in self.history}
    
    def get_stats(self) -> Dict:
        """Get current neuromodulator statistics."""
        return {
            'dopamine': self.dopamine.item(),
            'serotonin': self.serotonin.item(),
            'norepinephrine': self.norepinephrine.item(),
            'effective_lr': self.get_effective_learning_rate(),
            'exploration_rate': self.get_exploration_rate(),
            'avg_loss': self.avg_loss.item(),
            'avg_reward': self.avg_reward.item(),
        }


class DopamineModulatedOptimizer:
    """
    Optimizer wrapper that uses dopamine to modulate learning rate.
    
    Wraps any PyTorch optimizer and adjusts its learning rate
    based on the neuromodulation system.
    
    Args:
        optimizer: Base optimizer to wrap
        neuromod: NeuromodulationSystem instance
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        neuromod: NeuromodulationSystem,
    ):
        self.optimizer = optimizer
        self.neuromod = neuromod
        self._base_lrs = [pg['lr'] for pg in optimizer.param_groups]
    
    def step(self, loss: Optional[float] = None, reward: float = 0.0):
        """
        Take optimizer step with modulated learning rate.
        
        Args:
            loss: Current loss for neuromodulator update
            reward: Reward signal
        """
        # Update neuromodulators if loss provided
        if loss is not None:
            self.neuromod.update(loss, reward)
        
        # Get modulation factor
        effective_lr = self.neuromod.get_effective_learning_rate()
        modulation = effective_lr / self.neuromod.baseline_lr
        
        # Apply modulated learning rate
        for i, pg in enumerate(self.optimizer.param_groups):
            pg['lr'] = self._base_lrs[i] * modulation
        
        # Take step
        self.optimizer.step()
    
    def zero_grad(self):
        self.optimizer.zero_grad()
    
    @property
    def param_groups(self):
        return self.optimizer.param_groups
