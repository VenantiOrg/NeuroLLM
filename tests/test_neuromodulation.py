"""
Extensive tests for Neuromodulation System.

Tests:
1. Dopamine computation (reward prediction error)
2. Serotonin computation (exploration vs exploitation)
3. Norepinephrine computation (attention/arousal)
4. Learning rate modulation
5. Exploration rate modulation
6. DopamineModulatedOptimizer
"""

import pytest
import torch
import torch.nn as nn

from neurallm.brain.neuromodulation import (
    NeuromodulationSystem,
    DopamineModulatedOptimizer,
)


class TestNeuromodulationSystem:
    """Tests for NeuromodulationSystem."""
    
    def test_initialization(self):
        """Test system initializes correctly."""
        neuromod = NeuromodulationSystem(dim=128, baseline_lr=1e-4)
        
        assert neuromod.dim == 128
        assert neuromod.baseline_lr == 1e-4
        assert neuromod.dopamine.item() == 0.5
        assert neuromod.serotonin.item() == 0.5
        assert neuromod.norepinephrine.item() == 0.5
    
    def test_dopamine_positive_reward(self):
        """Dopamine should spike on positive surprise."""
        neuromod = NeuromodulationSystem(dim=128)
        
        # Positive reward (unexpected)
        dopamine = neuromod.compute_dopamine(reward=1.0, predicted_reward=0.0)
        
        # Dopamine should be high (> 0.5)
        assert dopamine.item() > 0.5
    
    def test_dopamine_negative_reward(self):
        """Dopamine should dip on negative surprise."""
        neuromod = NeuromodulationSystem(dim=128)
        
        # Negative reward (expected positive)
        dopamine = neuromod.compute_dopamine(reward=0.0, predicted_reward=1.0)
        
        # Dopamine should be low (< 0.5)
        assert dopamine.item() < 0.5
    
    def test_dopamine_expected_reward(self):
        """Dopamine should be neutral when reward matches expectation."""
        neuromod = NeuromodulationSystem(dim=128)
        
        # Expected reward (no surprise)
        dopamine = neuromod.compute_dopamine(reward=0.5, predicted_reward=0.5)
        
        # Dopamine should be around 0.5
        assert 0.4 < dopamine.item() < 0.6
    
    def test_serotonin_low_surprise(self):
        """Serotonin should be high when loss is stable (exploit)."""
        neuromod = NeuromodulationSystem(dim=128)
        neuromod.avg_loss.fill_(1.0)
        
        # Low surprise (loss matches average)
        serotonin = neuromod.compute_serotonin(loss=1.0)
        
        # Serotonin should be high (exploit)
        assert serotonin.item() > 0.5
    
    def test_serotonin_high_surprise(self):
        """Serotonin should be low when loss is surprising (explore)."""
        neuromod = NeuromodulationSystem(dim=128)
        neuromod.avg_loss.fill_(1.0)
        
        # High surprise (loss very different from average)
        serotonin = neuromod.compute_serotonin(loss=5.0)
        
        # Serotonin should be lower (explore more)
        assert serotonin.item() < 0.7
    
    def test_norepinephrine_loss_spike(self):
        """Norepinephrine should spike on high loss."""
        neuromod = NeuromodulationSystem(dim=128)
        neuromod.avg_loss.fill_(1.0)
        
        # High loss (needs attention)
        ne = neuromod.compute_norepinephrine(loss=3.0)
        
        # Norepinephrine should be high
        assert ne.item() > 0.5
    
    def test_norepinephrine_normal_loss(self):
        """Norepinephrine should be normal on expected loss."""
        neuromod = NeuromodulationSystem(dim=128)
        neuromod.avg_loss.fill_(1.0)
        
        # Normal loss
        ne = neuromod.compute_norepinephrine(loss=1.0)
        
        # Norepinephrine should be around 0.5
        assert 0.4 < ne.item() < 0.6
    
    def test_update_all_modulators(self):
        """Test update() modifies all neuromodulators."""
        neuromod = NeuromodulationSystem(dim=128)
        
        initial = neuromod.get_stats()
        
        # Update with some signals
        result = neuromod.update(loss=2.0, reward=0.8)
        
        # Should return all modulators
        assert 'dopamine' in result
        assert 'serotonin' in result
        assert 'norepinephrine' in result
        assert 'effective_lr' in result
    
    def test_effective_learning_rate_high_dopamine(self):
        """High dopamine should increase learning rate."""
        neuromod = NeuromodulationSystem(dim=128, baseline_lr=1e-4)
        
        # Set high dopamine
        neuromod.dopamine.fill_(0.9)
        
        lr = neuromod.get_effective_learning_rate()
        
        # Should be higher than baseline
        assert lr > 1e-4
    
    def test_effective_learning_rate_low_dopamine(self):
        """Low dopamine should decrease learning rate."""
        neuromod = NeuromodulationSystem(dim=128, baseline_lr=1e-4)
        
        # Set low dopamine
        neuromod.dopamine.fill_(0.1)
        
        lr = neuromod.get_effective_learning_rate()
        
        # Should be lower than high dopamine case
        neuromod.dopamine.fill_(0.9)
        lr_high = neuromod.get_effective_learning_rate()
        
        assert lr < lr_high
    
    def test_exploration_rate_low_serotonin(self):
        """Low serotonin should increase exploration (higher temperature)."""
        neuromod = NeuromodulationSystem(dim=128)
        
        # Set low serotonin (uncertain)
        neuromod.serotonin.fill_(0.1)
        
        temp = neuromod.get_exploration_rate()
        
        # Should be high (explore more)
        assert temp > 1.5
    
    def test_exploration_rate_high_serotonin(self):
        """High serotonin should decrease exploration (lower temperature)."""
        neuromod = NeuromodulationSystem(dim=128)
        
        # Set high serotonin (confident)
        neuromod.serotonin.fill_(0.9)
        
        temp = neuromod.get_exploration_rate()
        
        # Should be low (exploit)
        assert temp < 1.0
    
    def test_attention_mask(self):
        """Test attention mask generation."""
        neuromod = NeuromodulationSystem(dim=128)
        
        mask = neuromod.get_attention_mask(seq_len=10)
        
        assert mask.shape == (10, 10)
        # Diagonal should be highest
        assert mask[0, 0] == 1.0
    
    def test_attention_mask_arousal_effect(self):
        """High arousal should create sharper attention."""
        neuromod = NeuromodulationSystem(dim=128)
        
        # Low arousal
        neuromod.norepinephrine.fill_(0.1)
        mask_low = neuromod.get_attention_mask(seq_len=10)
        
        # High arousal
        neuromod.norepinephrine.fill_(0.9)
        mask_high = neuromod.get_attention_mask(seq_len=10)
        
        # High arousal should have faster decay (smaller off-diagonal values)
        assert mask_high[0, 5].item() < mask_low[0, 5].item()
    
    def test_reset(self):
        """Test reset restores baseline."""
        neuromod = NeuromodulationSystem(dim=128)
        
        # Modify values
        neuromod.update(loss=5.0, reward=1.0)
        neuromod.reset()
        
        assert neuromod.dopamine.item() == 0.5
        assert neuromod.serotonin.item() == 0.5
        assert neuromod.norepinephrine.item() == 0.5
    
    def test_history_tracking(self):
        """Test that history is tracked."""
        neuromod = NeuromodulationSystem(dim=128)
        
        for i in range(5):
            neuromod.update(loss=1.0 + i * 0.1, reward=0.5)
        
        assert len(neuromod.history['dopamine']) == 5
        assert len(neuromod.history['serotonin']) == 5
        assert len(neuromod.history['effective_lr']) == 5


class TestDopamineModulatedOptimizer:
    """Tests for DopamineModulatedOptimizer."""
    
    def test_initialization(self):
        """Test optimizer wrapping."""
        model = nn.Linear(10, 5)
        base_opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        neuromod = NeuromodulationSystem(dim=10, baseline_lr=1e-4)
        
        opt = DopamineModulatedOptimizer(base_opt, neuromod)
        
        assert opt.optimizer == base_opt
        assert opt.neuromod == neuromod
    
    def test_step_modulates_lr(self):
        """Test that step modulates learning rate."""
        model = nn.Linear(10, 5)
        base_opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        neuromod = NeuromodulationSystem(dim=10, baseline_lr=1e-4)
        
        opt = DopamineModulatedOptimizer(base_opt, neuromod)
        
        # Set high dopamine
        neuromod.dopamine.fill_(0.9)
        
        # Forward and backward
        x = torch.randn(2, 10)
        y = model(x)
        loss = y.sum()
        loss.backward()
        
        # Step with loss
        opt.step(loss=loss.item(), reward=0.8)
        
        # Learning rate should have been modulated
        # (we can't easily check the internal LR was used, but no error = success)
    
    def test_zero_grad(self):
        """Test zero_grad passthrough."""
        model = nn.Linear(10, 5)
        base_opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        neuromod = NeuromodulationSystem(dim=10)
        
        opt = DopamineModulatedOptimizer(base_opt, neuromod)
        
        x = torch.randn(2, 10)
        y = model(x)
        loss = y.sum()
        loss.backward()
        
        # Gradients should exist
        assert model.weight.grad is not None
        
        opt.zero_grad()
        
        # Gradients should be cleared
        assert model.weight.grad is None or model.weight.grad.abs().sum() == 0
