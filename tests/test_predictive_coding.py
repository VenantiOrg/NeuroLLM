"""
Extensive tests for Predictive Coding Layer.

Tests:
1. Basic forward pass
2. Prediction generation
3. Error computation
4. Precision weighting
5. State management
6. Hierarchical predictive coding
"""

import pytest
import torch
import torch.nn as nn

from neurallm.layers.predictive_layer import (
    PredictiveCodingLayer,
    HierarchicalPredictiveCoding,
    PredictiveTransformerBlock,
)


class TestPredictiveCodingLayer:
    """Tests for PredictiveCodingLayer."""
    
    def test_initialization(self):
        """Test layer initializes correctly."""
        layer = PredictiveCodingLayer(dim=128)
        
        assert layer.dim == 128
        assert layer.error_gain == 1.0
        assert layer.prev_hidden is None
    
    def test_forward_2d(self):
        """Test forward with 2D input."""
        layer = PredictiveCodingLayer(dim=128)
        
        x = torch.randn(4, 128)  # (batch, dim)
        y = layer(x)
        
        # Should add seq dimension
        assert y.shape == (4, 1, 128)
    
    def test_forward_3d(self):
        """Test forward with 3D input."""
        layer = PredictiveCodingLayer(dim=128)
        
        x = torch.randn(4, 10, 128)  # (batch, seq, dim)
        y = layer(x)
        
        assert y.shape == (4, 10, 128)
    
    def test_first_call_passthrough(self):
        """First call should mostly pass through (no prediction yet)."""
        layer = PredictiveCodingLayer(dim=128)
        
        x = torch.randn(4, 10, 128)
        y = layer(x)
        
        # Output should be normalized version of input
        assert y.shape == x.shape
    
    def test_second_call_uses_prediction(self):
        """Second call should use prediction from first."""
        layer = PredictiveCodingLayer(dim=128)
        
        x1 = torch.randn(4, 10, 128)
        y1 = layer(x1)
        
        x2 = torch.randn(4, 10, 128)
        y2, info = layer(x2, return_prediction=True)
        
        # Should have non-zero prediction
        assert info['prediction'].abs().sum() > 0
        assert info['error'].abs().sum() > 0
    
    def test_return_prediction_info(self):
        """Test return_prediction returns full info."""
        layer = PredictiveCodingLayer(dim=128)
        
        x = torch.randn(4, 10, 128)
        y, info = layer(x, return_prediction=True)
        
        assert 'prediction' in info
        assert 'error' in info
        assert 'error_magnitude' in info
    
    def test_precision_weighting(self):
        """Test that precision weighting is applied."""
        layer = PredictiveCodingLayer(dim=128, learn_precision=True)
        
        actual = torch.randn(4, 10, 128)
        predicted = torch.randn(4, 10, 128)
        
        weighted, raw = layer.compute_error(actual, predicted)
        
        # Weighted should be different from raw (precision applied)
        assert not torch.allclose(weighted, raw)
    
    def test_no_precision_weighting(self):
        """Test without precision weighting."""
        layer = PredictiveCodingLayer(dim=128, learn_precision=False)
        
        actual = torch.randn(4, 10, 128)
        predicted = torch.randn(4, 10, 128)
        
        weighted, raw = layer.compute_error(actual, predicted)
        
        # Should be same (no precision)
        assert torch.allclose(weighted, raw * layer.error_gain)
    
    def test_error_gain(self):
        """Test error gain amplification."""
        layer = PredictiveCodingLayer(dim=128, error_gain=2.0, learn_precision=False)
        
        actual = torch.randn(4, 10, 128)
        predicted = torch.zeros(4, 10, 128)
        
        weighted, raw = layer.compute_error(actual, predicted)
        
        # Weighted should be 2x raw
        assert torch.allclose(weighted, raw * 2.0)
    
    def test_reset_clears_state(self):
        """Test reset clears prediction state."""
        layer = PredictiveCodingLayer(dim=128)
        
        x = torch.randn(4, 10, 128)
        layer(x)
        
        assert layer.prev_hidden is not None
        
        layer.reset()
        
        assert layer.prev_hidden is None
    
    def test_prediction_error_tracking(self):
        """Test prediction error history is tracked."""
        layer = PredictiveCodingLayer(dim=128)
        
        for _ in range(5):
            x = torch.randn(4, 10, 128)
            layer(x)
        
        # After first call, errors should be tracked
        assert layer.error_idx >= 4  # First call doesn't track error
    
    def test_avg_prediction_error(self):
        """Test average prediction error computation."""
        layer = PredictiveCodingLayer(dim=128)
        
        for _ in range(10):
            x = torch.randn(4, 10, 128)
            layer(x)
        
        avg_error = layer.get_avg_prediction_error()
        
        assert avg_error >= 0
    
    def test_shape_change_resets(self):
        """Test that shape change resets state."""
        layer = PredictiveCodingLayer(dim=128)
        
        # First shape
        x1 = torch.randn(4, 10, 128)
        layer(x1)
        
        # Different sequence length
        x2 = torch.randn(4, 5, 128)
        y2 = layer(x2)
        
        # Should handle without error
        assert y2.shape == (4, 5, 128)
    
    def test_batch_change_resets(self):
        """Test that batch size change resets state."""
        layer = PredictiveCodingLayer(dim=128)
        
        # First batch
        x1 = torch.randn(4, 10, 128)
        layer(x1)
        
        # Different batch size
        x2 = torch.randn(2, 10, 128)
        y2 = layer(x2)
        
        assert y2.shape == (2, 10, 128)
    
    def test_gradient_flow(self):
        """Test gradients flow through layer."""
        layer = PredictiveCodingLayer(dim=128)
        
        x = torch.randn(4, 10, 128, requires_grad=True)
        y = layer(x)
        
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None


class TestHierarchicalPredictiveCoding:
    """Tests for HierarchicalPredictiveCoding."""
    
    def test_initialization(self):
        """Test hierarchical layer initializes."""
        layer = HierarchicalPredictiveCoding(num_levels=3, base_dim=128)
        
        assert layer.num_levels == 3
        assert len(layer.pred_layers) == 3
    
    def test_forward(self):
        """Test forward pass produces correct shape."""
        layer = HierarchicalPredictiveCoding(num_levels=3, base_dim=128)
        
        x = torch.randn(4, 10, 128)
        y = layer(x)
        
        assert y.shape == (4, 10, 128)
    
    def test_multiple_iterations(self):
        """Test multiple inference iterations."""
        layer = HierarchicalPredictiveCoding(num_levels=3, base_dim=128)
        
        x = torch.randn(4, 10, 128)
        
        y1 = layer(x, num_iterations=1)
        layer.reset()
        y3 = layer(x, num_iterations=3)
        
        # More iterations should refine (different output)
        assert not torch.allclose(y1, y3)
    
    def test_reset(self):
        """Test reset clears all layers."""
        layer = HierarchicalPredictiveCoding(num_levels=3, base_dim=128)
        
        x = torch.randn(4, 10, 128)
        layer(x)
        layer.reset()
        
        for pred_layer in layer.pred_layers:
            assert pred_layer.prev_hidden is None


class TestPredictiveTransformerBlock:
    """Tests for PredictiveTransformerBlock."""
    
    def test_initialization(self):
        """Test block initializes."""
        block = PredictiveTransformerBlock(dim=128, num_heads=4)
        
        assert block.dim == 128
        assert block.use_predictive == True
    
    def test_forward_with_predictive(self):
        """Test forward with predictive coding enabled."""
        block = PredictiveTransformerBlock(dim=128, num_heads=4, use_predictive=True)
        
        x = torch.randn(4, 10, 128)
        y = block(x)
        
        assert y.shape == x.shape
    
    def test_forward_without_predictive(self):
        """Test forward without predictive coding."""
        block = PredictiveTransformerBlock(dim=128, num_heads=4, use_predictive=False)
        
        x = torch.randn(4, 10, 128)
        y = block(x)
        
        assert y.shape == x.shape
    
    def test_reset(self):
        """Test reset clears predictive state."""
        block = PredictiveTransformerBlock(dim=128, num_heads=4)
        
        x = torch.randn(4, 10, 128)
        block(x)
        block.reset()
        
        assert block.predictive.prev_hidden is None
    
    def test_gradient_flow(self):
        """Test gradients flow through block."""
        block = PredictiveTransformerBlock(dim=128, num_heads=4)
        
        x = torch.randn(4, 10, 128, requires_grad=True)
        y = block(x)
        
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None
