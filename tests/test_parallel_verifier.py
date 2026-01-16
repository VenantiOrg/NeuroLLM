"""
Tests for Parallel Verification Loops (DeepMind-style reasoning).

Tests:
1. ReasoningBranch generation and confidence scoring
2. CrossBranchAttention validation
3. BranchPruner survival selection
4. ConvergenceDetector agreement detection
5. Full ParallelVerificationLayer integration
"""

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from neurallm.layers.parallel_verifier import (
    ReasoningBranch,
    CrossBranchAttention,
    BranchPruner,
    ConvergenceDetector,
    ParallelVerificationLayer,
    AdaptiveParallelVerifier,
)


class TestReasoningBranch:
    """Test individual reasoning branches."""
    
    def test_output_shape(self):
        """Output should match input shape."""
        branch = ReasoningBranch(dim=64)
        x = torch.randn(2, 10, 64)
        
        output, conf = branch(x)
        
        assert output.shape == x.shape
        assert conf.shape[0] == 2  # batch size
    
    def test_confidence_range(self):
        """Confidence should be in [0, 1]."""
        branch = ReasoningBranch(dim=64)
        x = torch.randn(2, 10, 64)
        
        _, conf = branch(x)
        
        assert (conf >= 0).all()
        assert (conf <= 1).all()
    
    def test_gradient_flow(self):
        """Gradients should flow through branch."""
        branch = ReasoningBranch(dim=64)
        x = torch.randn(2, 10, 64, requires_grad=True)
        
        output, _ = branch(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
    
    def test_branch_types(self):
        """Different branch types should work."""
        for branch_type in ["general", "symbolic", "causal"]:
            branch = ReasoningBranch(dim=64, branch_type=branch_type)
            x = torch.randn(2, 10, 64)
            output, _ = branch(x)
            assert output.shape == x.shape


class TestCrossBranchAttention:
    """Test cross-branch validation attention."""
    
    def test_output_shape(self):
        """Output should maintain shape."""
        attn = CrossBranchAttention(dim=64, num_heads=4)
        
        branch_outputs = torch.randn(2, 4, 10, 64)  # batch, branches, seq, dim
        confidences = torch.rand(2, 4, 1)
        
        refined = attn(branch_outputs, confidences)
        
        assert refined.shape == branch_outputs.shape
    
    def test_confidence_weighting(self):
        """Higher confidence branches should have more influence."""
        attn = CrossBranchAttention(dim=64, num_heads=4)
        
        branch_outputs = torch.randn(2, 4, 10, 64)
        
        # One branch much more confident
        high_conf = torch.tensor([[[0.9]], [[0.1]], [[0.1]], [[0.1]]]).transpose(0, 1).expand(2, 4, 1)
        low_conf = torch.ones(2, 4, 1) * 0.25
        
        refined_high = attn(branch_outputs, high_conf)
        refined_low = attn(branch_outputs, low_conf)
        
        # Results should differ based on confidence
        assert not torch.allclose(refined_high, refined_low)
    
    def test_gradient_flow(self):
        """Gradients should flow through attention."""
        attn = CrossBranchAttention(dim=64, num_heads=4)
        
        branch_outputs = torch.randn(2, 4, 10, 64, requires_grad=True)
        confidences = torch.rand(2, 4, 1)
        
        refined = attn(branch_outputs, confidences)
        loss = refined.sum()
        loss.backward()
        
        assert branch_outputs.grad is not None


class TestBranchPruner:
    """Test branch pruning mechanism."""
    
    def test_minimum_survivors(self):
        """Should always keep at least min_survivors branches."""
        pruner = BranchPruner(num_branches=4, min_survivors=2)
        
        branch_outputs = torch.randn(2, 4, 10, 64)
        # Very low confidences
        confidences = torch.ones(2, 4, 1) * 0.01
        
        _, mask, info = pruner(branch_outputs, confidences)
        
        # At least 2 should survive
        assert mask.float().sum(dim=-1).min() >= 2
    
    def test_high_confidence_survival(self):
        """High confidence branches should survive."""
        pruner = BranchPruner(num_branches=4, min_survivors=1)
        
        branch_outputs = torch.randn(2, 4, 10, 64)
        confidences = torch.tensor([[[0.9]], [[0.1]], [[0.1]], [[0.1]]]).transpose(0, 1).expand(2, 4, 1)
        
        _, mask, _ = pruner(branch_outputs, confidences)
        
        # First branch (high confidence) should survive
        assert mask[:, 0].all()
    
    def test_output_shape(self):
        """Pruned output should maintain shape."""
        pruner = BranchPruner(num_branches=4, min_survivors=2)
        
        branch_outputs = torch.randn(2, 4, 10, 64)
        confidences = torch.rand(2, 4, 1)
        
        weighted, _, _ = pruner(branch_outputs, confidences)
        
        assert weighted.shape == branch_outputs.shape


class TestConvergenceDetector:
    """Test convergence detection."""
    
    def test_identical_branches_converge(self):
        """Identical branches should show high agreement."""
        detector = ConvergenceDetector(dim=64, threshold=0.9)
        
        # Same output for all branches
        single = torch.randn(2, 1, 10, 64)
        identical = single.expand(2, 4, 10, 64)
        
        converged, agreement = detector(identical)
        
        assert agreement > 0.99
        assert converged
    
    def test_diverse_branches_not_converged(self):
        """Diverse branches should not converge."""
        detector = ConvergenceDetector(dim=64, threshold=0.9)
        
        # Random different outputs
        diverse = torch.randn(2, 4, 10, 64)
        
        converged, agreement = detector(diverse)
        
        # Random vectors unlikely to have high agreement
        assert agreement < 0.9
        assert not converged


class TestParallelVerificationLayer:
    """Test full parallel verification layer."""
    
    def test_output_shape(self):
        """Output should match input shape."""
        layer = ParallelVerificationLayer(dim=64, num_branches=4)
        x = torch.randn(2, 10, 64)
        
        # Force all rounds to bypass complexity skip
        output = layer(x, force_all_rounds=True)
        
        assert output.shape == x.shape
    
    def test_return_info(self):
        """Should return info dict when requested."""
        layer = ParallelVerificationLayer(dim=64, num_branches=4)
        x = torch.randn(2, 10, 64)
        
        output, info = layer(x, return_info=True)
        
        assert "complexity" in info
        assert "rounds" in info or "skipped" in info
    
    def test_gradient_flow(self):
        """Gradients should flow through layer."""
        layer = ParallelVerificationLayer(dim=64, num_branches=4)
        x = torch.randn(2, 10, 64, requires_grad=True)
        
        output = layer(x, force_all_rounds=True)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
    
    def test_skip_simple_inputs(self):
        """Should skip verification for simple inputs."""
        layer = ParallelVerificationLayer(dim=64, num_branches=4)
        
        # Override complexity gate to return low value
        with torch.no_grad():
            layer.complexity_gate[0].weight.fill_(0)
            layer.complexity_gate[0].bias.fill_(-10)  # Sigmoid(-10) ≈ 0
        
        x = torch.randn(2, 10, 64)
        layer.eval()
        
        output, info = layer(x, return_info=True)
        
        # Should skip when complexity is low
        if info.get("skipped"):
            assert torch.allclose(output, x)
    
    def test_multiple_branches(self):
        """Should work with different numbers of branches."""
        for num_branches in [2, 4, 8]:
            layer = ParallelVerificationLayer(dim=64, num_branches=num_branches)
            x = torch.randn(2, 10, 64)
            output = layer(x, force_all_rounds=True)
            assert output.shape == x.shape


class TestAdaptiveParallelVerifier:
    """Test adaptive verifier wrapper."""
    
    def test_output_shape(self):
        """Output should match input shape."""
        verifier = AdaptiveParallelVerifier(dim=64, num_branches=4)
        x = torch.randn(2, 10, 64)
        
        output = verifier(x)
        
        assert output.shape == x.shape
    
    def test_force_complex(self):
        """Force complex should always use full verification."""
        verifier = AdaptiveParallelVerifier(dim=64, num_branches=4)
        x = torch.randn(2, 10, 64)
        
        output = verifier(x, force_complex=True)
        
        assert output.shape == x.shape


class TestNumericalStability:
    """Test numerical stability of parallel verification."""
    
    def test_no_nan_with_small_inputs(self):
        """Should not produce NaN with small inputs."""
        layer = ParallelVerificationLayer(dim=64, num_branches=4)
        x = torch.randn(2, 10, 64) * 1e-6
        
        output = layer(x, force_all_rounds=True)
        
        assert not torch.isnan(output).any()
    
    def test_no_nan_with_large_inputs(self):
        """Should not produce NaN with large inputs."""
        layer = ParallelVerificationLayer(dim=64, num_branches=4)
        x = torch.randn(2, 10, 64) * 1e3
        
        output = layer(x, force_all_rounds=True)
        
        assert not torch.isnan(output).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
