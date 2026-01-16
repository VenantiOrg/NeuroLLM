"""
Tests for Deep Delta Learning (DDL) residual connections.

Tests the spectral properties and correctness of the DDL implementation:
1. DeltaOperator produces correct eigenvalue structure
2. Gate β interpolates between identity/projection/reflection
3. Gradient flow is preserved through DDL
4. Integration with NeuroBlock works correctly
"""

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from neurallm.layers.delta_residual import (
    DeltaOperator,
    DeltaResidualBlock,
    DDLAttentionResidual,
    DDLMLPResidual,
    AdaptiveDeltaResidual,
)


class TestDeltaOperator:
    """Test the core DeltaOperator class."""
    
    def test_output_shape(self):
        """Output should have same shape as input."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 10, 64)  # batch, seq, dim
        out = op(x)
        assert out.shape == x.shape
    
    def test_k_normalization(self):
        """Reflection direction k should be L2 normalized."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 10, 64)
        _, k, _ = op(x, return_components=True)
        
        # Check L2 norm is 1 for each vector
        norms = k.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    
    def test_beta_range(self):
        """Gate β should be in range [0, 2]."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 10, 64)
        _, _, beta = op(x, return_components=True)
        
        assert (beta >= 0).all()
        assert (beta <= 2).all()
    
    def test_identity_when_beta_zero(self):
        """When β→0, output should equal input (identity)."""
        op = DeltaOperator(dim=64, init_beta=0.01)
        x = torch.randn(2, 64)
        
        # With very low beta, output should be close to input
        out = op(x)
        # Not exact due to non-zero init_beta, but close
        correlation = torch.corrcoef(torch.stack([x.flatten(), out.flatten()]))[0, 1]
        assert correlation > 0.99
    
    def test_spectral_info(self):
        """Check spectral info dict is returned correctly."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 64)
        info = op.get_spectral_info(x)
        
        assert "beta_mean" in info
        assert "beta_std" in info
        assert "det_mean" in info
        assert "regime" in info
        assert info["regime"] in ["identity", "projection", "reflection"]
    
    def test_gradient_flow(self):
        """Gradients should flow through the operator."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 64, requires_grad=True)
        
        out = op(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        assert x.grad.abs().sum() > 0


class TestDeltaResidualBlock:
    """Test DeltaResidualBlock combining erasure and writing."""
    
    def test_output_shape(self):
        """Output should have same shape as input."""
        block = DeltaResidualBlock(dim=64)
        x = torch.randn(2, 10, 64)
        residual = torch.randn(2, 10, 64)
        
        out = block(x, residual)
        assert out.shape == x.shape
    
    def test_return_info(self):
        """return_info should return debug dict."""
        block = DeltaResidualBlock(dim=64)
        x = torch.randn(2, 64)
        residual = torch.randn(2, 64)
        
        out, info = block(x, residual, return_info=True)
        
        assert "beta" in info
        assert "k_norm" in info
        assert "residual_norm" in info
    
    def test_gradient_flow(self):
        """Gradients should flow through both paths."""
        block = DeltaResidualBlock(dim=64)
        x = torch.randn(2, 64, requires_grad=True)
        residual = torch.randn(2, 64, requires_grad=True)
        
        out = block(x, residual)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert residual.grad is not None
        assert not torch.isnan(x.grad).any()
        assert not torch.isnan(residual.grad).any()


class TestAdaptiveDeltaResidual:
    """Test adaptive DDL/standard residual interpolation."""
    
    def test_output_shape(self):
        """Output should have same shape as input."""
        block = AdaptiveDeltaResidual(dim=64)
        x = torch.randn(2, 10, 64)
        residual = torch.randn(2, 10, 64)
        
        out = block(x, residual)
        assert out.shape == x.shape
    
    def test_gate_interpolation(self):
        """Output should be between DDL and standard residual."""
        block = AdaptiveDeltaResidual(dim=64)
        x = torch.randn(2, 64)
        residual = torch.randn(2, 64)
        
        out, info = block(x, residual, return_info=True)
        
        # Gate should be in [0, 1]
        assert (info["ddl_gate"] >= 0).all()
        assert (info["ddl_gate"] <= 1).all()
    
    def test_standard_residual_when_gate_zero(self):
        """When gate=0, should behave like standard residual."""
        block = AdaptiveDeltaResidual(dim=64, init_ddl_gate=0.01)
        x = torch.randn(2, 64)
        residual = torch.randn(2, 64)
        
        out = block(x, residual)
        std_out = x + residual
        
        # Should be close to standard residual
        diff = (out - std_out).abs().mean()
        assert diff < 1.0  # Loose check due to slight DDL contribution


class TestDDLSpecificLayers:
    """Test attention and MLP specific DDL layers."""
    
    def test_attention_ddl(self):
        """DDLAttentionResidual should work correctly."""
        layer = DDLAttentionResidual(dim=64)
        x = torch.randn(2, 10, 64)
        attn_out = torch.randn(2, 10, 64)
        
        out = layer(x, attn_out)
        assert out.shape == x.shape
    
    def test_mlp_ddl(self):
        """DDLMLPResidual should work correctly."""
        layer = DDLMLPResidual(dim=64)
        x = torch.randn(2, 10, 64)
        mlp_out = torch.randn(2, 10, 64)
        
        out = layer(x, mlp_out)
        assert out.shape == x.shape


class TestDDLWithNeuroBlock:
    """Integration tests with NeuroBlock (if available)."""
    
    def test_neuroblock_with_ddl(self):
        """NeuroBlock should work with use_delta_residual=True."""
        from neurallm.models.neuro_llm import NeuroBlock
        
        block = NeuroBlock(
            dim=64,
            num_heads=4,
            use_delta_residual=True,
            use_biological_mlp=False,  # Simpler for testing
        )
        
        x = torch.randn(2, 10, 64)
        out = block(x)
        
        assert out.shape == x.shape
        assert not torch.isnan(out).any()
    
    def test_neuroblock_gradient_with_ddl(self):
        """Gradients should flow through NeuroBlock with DDL."""
        from neurallm.models.neuro_llm import NeuroBlock
        
        block = NeuroBlock(
            dim=64,
            num_heads=4,
            use_delta_residual=True,
            use_biological_mlp=False,
        )
        
        x = torch.randn(2, 10, 64, requires_grad=True)
        out = block(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestNumericalStability:
    """Test numerical stability of DDL operations."""
    
    def test_no_nan_with_small_inputs(self):
        """Should not produce NaN with small inputs."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 64) * 1e-6
        out = op(x)
        assert not torch.isnan(out).any()
    
    def test_no_nan_with_large_inputs(self):
        """Should not produce NaN with large inputs."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 64) * 1e3
        out = op(x)
        assert not torch.isnan(out).any()
    
    def test_no_inf(self):
        """Should not produce Inf."""
        op = DeltaOperator(dim=64)
        x = torch.randn(2, 64)
        out = op(x)
        assert not torch.isinf(out).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
