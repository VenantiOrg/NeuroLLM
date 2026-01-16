"""
Unit tests for dendritic neuron core components.
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from neurallm.core.dendritic_neuron import DendriticNeuron, SimpleDendriticNeuron
from neurallm.core.dendritic_layer import DendriticLayer, DendriticLayerWithRouter
from neurallm.core.masks import (
    create_contiguous_mask,
    create_random_mask,
    create_overlapping_mask,
    get_mask_coverage,
)
from neurallm.core.activations import DendriticSpike, SomaticGate


class TestMasks:
    """Test mask generation functions."""
    
    def test_contiguous_mask_shape(self):
        mask = create_contiguous_mask(4, 100)
        assert mask.shape == (4, 100)
    
    def test_contiguous_mask_coverage(self):
        """Each input should be covered by exactly one branch."""
        mask = create_contiguous_mask(4, 100)
        coverage = mask.sum(dim=0)
        assert torch.allclose(coverage, torch.ones(100))
    
    def test_contiguous_mask_partition(self):
        """Branches should not overlap."""
        mask = create_contiguous_mask(4, 100)
        # Each column should have exactly one 1
        assert (mask.sum(dim=0) == 1).all()
    
    def test_random_mask_no_overlap(self):
        """Random mask without overlap should partition inputs."""
        torch.manual_seed(42)
        mask = create_random_mask(4, 100, overlap=False)
        coverage = mask.sum(dim=0)
        # Each input assigned to at most one branch
        assert (coverage <= 1).all()
    
    def test_overlapping_mask(self):
        mask = create_overlapping_mask(4, 100, overlap_ratio=0.25)
        assert mask.shape == (4, 100)
        # Should have some overlap
        coverage = mask.sum(dim=0)
        assert (coverage > 1).any()  # Some inputs covered by multiple branches
    
    def test_mask_coverage_stats(self):
        mask = create_contiguous_mask(4, 100)
        stats = get_mask_coverage(mask)
        assert stats["num_branches"] == 4
        assert stats["num_inputs"] == 100
        assert stats["coverage_ratio"] == 1.0
        assert stats["uncovered_inputs"] == 0


class TestActivations:
    """Test activation functions."""
    
    def test_dendritic_spike_output_range(self):
        spike = DendriticSpike(threshold=0.5, sharpness=10.0)
        x = torch.randn(32, 8)
        y = spike(x)
        assert (y >= 0).all() and (y <= 1).all()
    
    def test_dendritic_spike_threshold_behavior(self):
        spike = DendriticSpike(threshold=0.5, sharpness=100.0)
        x_below = torch.tensor([0.3])
        x_above = torch.tensor([0.7])
        
        y_below = spike(x_below)
        y_above = spike(x_above)
        
        # With high sharpness, should be nearly binary
        assert y_below.item() < 0.1
        assert y_above.item() > 0.9
    
    def test_dendritic_spike_gradient(self):
        spike = DendriticSpike(threshold=0.5, sharpness=10.0, learnable_threshold=True)
        x = torch.randn(32, 8, requires_grad=True)
        y = spike(x)
        loss = y.sum()
        loss.backward()
        
        # Check gradients exist
        assert x.grad is not None
        assert spike.threshold.grad is not None
    
    def test_somatic_gate_sum_mode(self):
        gate = SomaticGate(num_branches=4, threshold=2.0, mode="sum")
        spikes = torch.tensor([[1.0, 1.0, 0.0, 0.0]])  # 2 branches active
        output = gate(spikes)
        assert output.shape == (1,)
    
    def test_somatic_gate_threshold_effect(self):
        gate = SomaticGate(num_branches=4, threshold=3.0, mode="sum", learnable=False)
        
        # 2 branches active - below threshold
        spikes_low = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        # 4 branches active - above threshold
        spikes_high = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        
        out_low = gate(spikes_low)
        out_high = gate(spikes_high)
        
        assert out_low.item() < out_high.item()


class TestDendriticNeuron:
    """Test single dendritic neuron."""
    
    def test_output_shape(self):
        neuron = DendriticNeuron(num_inputs=100, num_branches=4)
        x = torch.randn(32, 100)
        y = neuron(x)
        assert y.shape == (32,)
    
    def test_output_range(self):
        neuron = DendriticNeuron(num_inputs=100, num_branches=4)
        x = torch.randn(32, 100)
        y = neuron(x)
        assert (y >= 0).all() and (y <= 1).all()
    
    def test_gradient_flow(self):
        neuron = DendriticNeuron(num_inputs=100, num_branches=4)
        x = torch.randn(32, 100, requires_grad=True)
        y = neuron(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        # Check all parameters have gradients
        for name, param in neuron.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
    
    def test_branch_spikes_shape(self):
        neuron = DendriticNeuron(num_inputs=100, num_branches=4)
        x = torch.randn(32, 100)
        spikes = neuron.get_branch_spikes(x)
        assert spikes.shape == (32, 4)
    
    def test_different_mask_types(self):
        for mask_type in ["contiguous", "random", "overlapping"]:
            neuron = DendriticNeuron(num_inputs=100, num_branches=4, mask_type=mask_type)
            x = torch.randn(32, 100)
            y = neuron(x)
            assert y.shape == (32,)


class TestDendriticLayer:
    """Test dendritic layer (multiple neurons)."""
    
    def test_output_shape(self):
        layer = DendriticLayer(in_features=100, out_features=50, num_branches=4)
        x = torch.randn(32, 100)
        y = layer(x)
        assert y.shape == (32, 50)
    
    def test_output_range(self):
        layer = DendriticLayer(in_features=100, out_features=50, num_branches=4)
        x = torch.randn(32, 100)
        y = layer(x)
        assert (y >= 0).all() and (y <= 1).all()
    
    def test_gradient_flow(self):
        layer = DendriticLayer(in_features=100, out_features=50, num_branches=4)
        x = torch.randn(32, 100, requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert layer.branch_weights.grad is not None
    
    def test_branch_spikes_shape(self):
        layer = DendriticLayer(in_features=100, out_features=50, num_branches=4)
        x = torch.randn(32, 100)
        spikes = layer.get_branch_spikes(x)
        assert spikes.shape == (32, 50, 4)
    
    def test_return_branch_info(self):
        layer = DendriticLayer(in_features=100, out_features=50, num_branches=4,
                               return_branch_info=True)
        x = torch.randn(32, 100)
        output, spikes = layer(x)
        assert output.shape == (32, 50)
        assert spikes.shape == (32, 50, 4)


class TestDendriticLayerWithRouter:
    """Test dendritic layer with learned routing."""
    
    def test_output_shape(self):
        layer = DendriticLayerWithRouter(in_features=100, out_features=50, 
                                         num_branches=8, top_k=2)
        x = torch.randn(32, 100)
        y = layer(x)
        assert y.shape == (32, 50)
    
    def test_gradient_flow(self):
        layer = DendriticLayerWithRouter(in_features=100, out_features=50,
                                         num_branches=8, top_k=2)
        x = torch.randn(32, 100, requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert layer.router.weight.grad is not None


class TestSimpleDendriticNeuron:
    """Test simplified neuron for educational purposes."""
    
    def test_output_shape(self):
        neuron = SimpleDendriticNeuron(num_inputs=100, num_branches=4)
        x = torch.randn(32, 100)
        y = neuron(x)
        assert y.shape == (32,)
    
    def test_gradient_flow(self):
        neuron = SimpleDendriticNeuron(num_inputs=100, num_branches=4)
        x = torch.randn(32, 100, requires_grad=True)
        y = neuron(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
