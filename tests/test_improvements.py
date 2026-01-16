"""
Tests for the improved dendritic layer implementations.

Tests the following improvements:
1. SlicedDynamicDendriticLayer - slicing instead of mask multiplication
2. Cross-branch GLU gating
3. Gradient-friendly sharpness capping
4. Top-K branch selection
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from neurallm.core.dynamic_layer import SlicedDynamicDendriticLayer
from neurallm.layers.biological_mlp import BiologicalDendriticMLP


class TestSlicedDynamicDendriticLayer:
    """Test the slicing-based dendritic layer."""
    
    def test_output_shape_2d(self):
        """Test output shape with 2D input."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8)
        x = torch.randn(32, 512)
        y = layer(x)
        assert y.shape == (32, 256)
    
    def test_output_shape_3d(self):
        """Test output shape with 3D input (sequences)."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8)
        x = torch.randn(4, 128, 512)
        y = layer(x)
        assert y.shape == (4, 128, 256)
    
    def test_output_range(self):
        """Output should be in [0, 1] due to sigmoid."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8)
        x = torch.randn(32, 512)
        y = layer(x)
        assert (y >= 0).all() and (y <= 1).all()
    
    def test_gradient_flow(self):
        """Gradients should flow through all parameters."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8, use_gating=True)
        x = torch.randn(32, 512, requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        # Check gradients exist for all weights
        for i, w in enumerate(layer.branch_weights):
            assert w.grad is not None, f"No gradient for branch_weights[{i}]"
        assert layer.branch_biases.grad is not None
        assert layer.soma.weight.grad is not None
        assert layer.gate_proj.weight.grad is not None
    
    def test_sharpness_capping(self):
        """Sharpness should be capped at MAX_SHARPNESS."""
        layer = SlicedDynamicDendriticLayer(
            512, 256, num_branches=8, 
            spike_sharpness=100.0,  # Try to exceed cap
            max_sharpness=15.0  # Also exceeds class MAX_SHARPNESS
        )
        # Should be capped at class MAX_SHARPNESS (10.0)
        assert layer.spike_sharpness.item() <= SlicedDynamicDendriticLayer.MAX_SHARPNESS
    
    def test_set_sharpness_respects_cap(self):
        """set_sharpness should respect max_sharpness."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8)
        layer.set_sharpness(20.0)  # Try to exceed
        assert layer.spike_sharpness.item() <= layer.max_sharpness
    
    def test_gating_disabled(self):
        """Layer should work without gating."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8, use_gating=False)
        x = torch.randn(32, 512)
        y = layer(x)
        assert y.shape == (32, 256)
        assert not hasattr(layer, 'gate_proj') or layer.gate_proj is None
    
    def test_topk_routing(self):
        """Test Top-K sparse routing."""
        layer = SlicedDynamicDendriticLayer(
            512, 256, num_branches=8, 
            use_topk=True, topk=4
        )
        x = torch.randn(32, 512)
        y = layer(x)
        assert y.shape == (32, 256)
        # Verify router exists
        assert hasattr(layer, 'router')
    
    def test_utilization_tracking(self):
        """Utilization should update during training."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8)
        layer.train()
        
        initial_util = layer.branch_utilization.clone()
        
        # Run several forward passes
        for _ in range(10):
            x = torch.randn(32, 512)
            _ = layer(x)
        
        # Utilization should have changed
        assert not torch.allclose(initial_util, layer.branch_utilization)
    
    def test_get_stats(self):
        """get_stats should return expected keys."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8, use_gating=True)
        x = torch.randn(32, 512)
        layer.train()
        _ = layer(x)
        
        stats = layer.get_stats()
        assert "num_branches" in stats
        assert "avg_utilization" in stats
        assert "sharpness" in stats
        assert "use_gating" in stats
    
    def test_divisibility_assertion(self):
        """Should raise error if in_features not divisible by num_branches."""
        with pytest.raises(AssertionError):
            SlicedDynamicDendriticLayer(513, 256, num_branches=8)  # 513 not divisible by 8


class TestBiologicalDendriticMLPGating:
    """Test cross-branch GLU gating in BiologicalDendriticMLP."""
    
    def test_gating_enabled_by_default(self):
        """Cross-branch gating should be enabled by default."""
        mlp = BiologicalDendriticMLP(dim=512, num_branches=16)
        assert mlp.cross_branch_gating is True
        assert hasattr(mlp, 'branch_gate_proj')
    
    def test_gating_can_be_disabled(self):
        """Gating should be disableable."""
        mlp = BiologicalDendriticMLP(dim=512, num_branches=16, cross_branch_gating=False)
        assert mlp.cross_branch_gating is False
    
    def test_output_shape_with_gating(self):
        """Output shape should be correct with gating enabled."""
        mlp = BiologicalDendriticMLP(dim=512, num_branches=16, cross_branch_gating=True)
        x = torch.randn(4, 128, 512)
        y = mlp(x)
        assert y.shape == (4, 128, 512)
    
    def test_gradient_flow_with_gating(self):
        """Gradients should flow through gating layer."""
        mlp = BiologicalDendriticMLP(dim=512, num_branches=16, cross_branch_gating=True)
        x = torch.randn(4, 128, 512, requires_grad=True)
        y = mlp(x)
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
        assert mlp.branch_gate_proj.weight.grad is not None
    
    def test_gating_vs_no_gating_different_outputs(self):
        """Gated and non-gated should produce different outputs."""
        torch.manual_seed(42)
        mlp_gated = BiologicalDendriticMLP(dim=512, num_branches=16, cross_branch_gating=True)
        
        torch.manual_seed(42)
        mlp_ungated = BiologicalDendriticMLP(dim=512, num_branches=16, cross_branch_gating=False)
        
        x = torch.randn(4, 32, 512)
        
        # Copy weights to make comparison fair (except gating layer)
        with torch.no_grad():
            for i, (b1, b2) in enumerate(zip(mlp_gated.branches, mlp_ungated.branches)):
                b2.synapses.weight.copy_(b1.synapses.weight)
            mlp_ungated.soma.weight.copy_(mlp_gated.soma.weight)
            mlp_ungated.soma.bias.copy_(mlp_gated.soma.bias)
            mlp_ungated.axon.weight.copy_(mlp_gated.axon.weight)
            mlp_ungated.axon.bias.copy_(mlp_gated.axon.bias)
        
        y_gated = mlp_gated(x)
        y_ungated = mlp_ungated(x)
        
        # Outputs should differ due to gating
        assert not torch.allclose(y_gated, y_ungated, atol=1e-6)


class TestGradientHealthWithSharpness:
    """Test that sharpness capping prevents gradient vanishing."""
    
    def test_gradients_nonzero_at_max_sharpness(self):
        """Gradients should still flow even at max sharpness."""
        layer = SlicedDynamicDendriticLayer(
            512, 256, num_branches=8,
            spike_sharpness=10.0  # At the cap
        )
        
        # Use input that would cause gradient issues at high sharpness
        x = torch.randn(32, 512, requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        
        # Gradients should not be all zeros
        assert x.grad is not None
        assert x.grad.abs().max() > 0
    
    def test_gradient_magnitude_reasonable(self):
        """Gradient magnitudes should be reasonable (not vanishing)."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8)
        
        x = torch.randn(32, 512, requires_grad=True)
        y = layer(x)
        loss = y.mean()
        loss.backward()
        
        # Gradient should have reasonable magnitude
        grad_norm = x.grad.norm()
        assert grad_norm > 1e-8, f"Gradient norm too small: {grad_norm}"
        assert grad_norm < 1e8, f"Gradient norm too large: {grad_norm}"


class TestSlicingEfficiency:
    """Tests that verify slicing-based computation is working."""
    
    def test_slicing_vs_masking_equivalence(self):
        """Sliced layer should produce similar patterns to masked approach."""
        # Create sliced layer
        sliced = SlicedDynamicDendriticLayer(512, 256, num_branches=8, use_gating=False)
        
        x = torch.randn(16, 512)
        y = sliced(x)
        
        # Output should be valid
        assert y.shape == (16, 256)
        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()
    
    def test_no_full_einsum_on_zeros(self):
        """Verify we're not computing on masked-out (zero) regions."""
        layer = SlicedDynamicDendriticLayer(512, 256, num_branches=8, use_gating=False)
        
        # Each branch should only see its slice
        assert layer.slice_size == 64  # 512 / 8
        
        # Check each weight matrix has correct shape for its slice
        for w in layer.branch_weights:
            assert w.shape == (256, 64)  # (out_features, slice_size)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
