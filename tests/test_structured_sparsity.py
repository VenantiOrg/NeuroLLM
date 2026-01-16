"""
Tests for Structured Sparsity (Lottery Ticket Hypothesis implementation).

Tests:
1. 2:4 sparsity pattern correctness
2. Magnitude-based pruning
3. Sparsity scheduler
4. Integration with model layers
"""

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from neurallm.utils.structured_sparsity import (
    apply_2_4_sparsity,
    compute_sparsity,
    magnitude_prune_,
    SparsityScheduler,
    PrunedLinear,
    convert_to_sparse_model,
    lottery_ticket_prune,
    get_prunable_layers,
)


class Test2_4Sparsity:
    """Test 2:4 structured sparsity pattern."""
    
    def test_basic_pattern(self):
        """Verify 2:4 keeps exactly 2 of 4 elements."""
        x = torch.tensor([0.1, 0.5, 0.3, 0.8])
        sparse = apply_2_4_sparsity(x)
        
        # Should keep 0.5 and 0.8 (largest magnitudes)
        assert (sparse != 0).sum() == 2
        assert sparse[1] == 0.5
        assert sparse[3] == 0.8
    
    def test_2d_tensor(self):
        """Test 2:4 sparsity on 2D weight matrix."""
        w = torch.randn(16, 64)
        sparse = apply_2_4_sparsity(w, dim=-1)
        
        # Each row should have 50% sparsity (2 of 4 pattern)
        for i in range(w.shape[0]):
            row = sparse[i]
            # Check each group of 4
            for j in range(0, len(row), 4):
                group = row[j:j+4]
                assert (group != 0).sum() == 2, f"Row {i}, group starting at {j}"
    
    def test_3d_tensor(self):
        """Test 2:4 sparsity on 3D tensor."""
        x = torch.randn(2, 10, 64)
        sparse = apply_2_4_sparsity(x, dim=-1)
        
        assert sparse.shape == x.shape
        # 50% sparsity expected
        sparsity = compute_sparsity(sparse)
        assert 0.45 < sparsity < 0.55
    
    def test_preserves_values(self):
        """Kept values should be unchanged."""
        x = torch.randn(8)
        sparse = apply_2_4_sparsity(x)
        
        # Non-zero values in sparse should match original
        for i in range(len(x)):
            if sparse[i] != 0:
                assert sparse[i] == x[i]
    
    def test_padding_handling(self):
        """Test handling of tensors not divisible by 4."""
        x = torch.randn(10)  # Not divisible by 4
        sparse = apply_2_4_sparsity(x)
        
        assert sparse.shape == x.shape
        # Should not crash


class TestMagnitudePruning:
    """Test magnitude-based pruning."""
    
    def test_unstructured_pruning(self):
        """Test unstructured magnitude pruning."""
        linear = nn.Linear(64, 32)
        
        stats = magnitude_prune_(linear, sparsity=0.5, pattern="unstructured")
        
        assert stats["pruned"]
        assert 0.45 < stats["actual_sparsity"] < 0.55
    
    def test_structured_pruning(self):
        """Test 2:4 structured pruning."""
        linear = nn.Linear(64, 32)
        
        stats = magnitude_prune_(linear, sparsity=0.5, pattern="2:4")
        
        assert stats["pruned"]
        assert stats["pattern"] == "2:4"
        # 2:4 gives exactly 50% sparsity
        assert 0.49 < stats["actual_sparsity"] < 0.51
    
    def test_gradients_still_work(self):
        """Pruned layer should still support gradients."""
        linear = nn.Linear(64, 32)
        magnitude_prune_(linear, sparsity=0.5)
        
        x = torch.randn(2, 64, requires_grad=True)
        out = linear(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None


class TestComputeSparsity:
    """Test sparsity computation."""
    
    def test_dense_tensor(self):
        """Dense tensor should have 0 sparsity."""
        x = torch.randn(100)
        assert compute_sparsity(x) < 0.01
    
    def test_sparse_tensor(self):
        """Sparse tensor should report correct sparsity."""
        x = torch.zeros(100)
        x[:50] = torch.randn(50)
        assert 0.49 < compute_sparsity(x) < 0.51
    
    def test_all_zeros(self):
        """All zeros should be 100% sparse."""
        x = torch.zeros(100)
        assert compute_sparsity(x) == 1.0


class TestSparsityScheduler:
    """Test gradual sparsification scheduler."""
    
    def test_cubic_schedule(self):
        """Test cubic sparsity schedule."""
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.Linear(32, 16),
        )
        
        scheduler = SparsityScheduler(
            model,
            target_sparsity=0.5,
            start_step=0,
            end_step=100,
            pruning_frequency=10,
        )
        
        # At step 0, sparsity should start low
        initial = scheduler.get_current_sparsity()
        assert initial < 0.1
        
        # Advance to end
        for _ in range(100):
            scheduler.step()
        
        # At end, should be at target
        final = scheduler.get_current_sparsity()
        assert abs(final - 0.5) < 0.01
    
    def test_pruning_steps(self):
        """Test that pruning happens at correct intervals."""
        model = nn.Sequential(nn.Linear(64, 32))
        
        scheduler = SparsityScheduler(
            model,
            target_sparsity=0.5,
            start_step=0,
            end_step=100,
            pruning_frequency=10,
        )
        
        prune_count = 0
        for _ in range(100):
            result = scheduler.step()
            if result is not None:
                prune_count += 1
        
        # Should prune at steps 10, 20, 30, ..., 100
        assert prune_count == 10
    
    def test_exclude_layers(self):
        """Test layer exclusion."""
        model = nn.Sequential(
            nn.Linear(64, 32),  # 0
            nn.Linear(32, 16),  # 1
        )
        
        scheduler = SparsityScheduler(
            model,
            target_sparsity=0.5,
            exclude_layers=["0"],
        )
        
        # Only layer "1" should be prunable
        assert len(scheduler.prunable_layers) == 1


class TestPrunedLinear:
    """Test PrunedLinear layer."""
    
    def test_forward(self):
        """Test forward pass."""
        layer = PrunedLinear(64, 32, sparsity=0.5, pattern="2:4")
        layer.apply_sparsity()
        
        x = torch.randn(2, 64)
        out = layer(x)
        
        assert out.shape == (2, 32)
    
    def test_actual_sparsity(self):
        """Test sparsity measurement."""
        layer = PrunedLinear(64, 32, sparsity=0.5, pattern="2:4")
        layer.apply_sparsity()
        
        sparsity = layer.actual_sparsity()
        assert 0.49 < sparsity < 0.51
    
    def test_gradient_flow(self):
        """Test gradient flow through pruned layer."""
        layer = PrunedLinear(64, 32, sparsity=0.5)
        layer.apply_sparsity()
        
        x = torch.randn(2, 64, requires_grad=True)
        out = layer(x)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert layer.weight.grad is not None


class TestConvertToSparse:
    """Test model conversion to sparse."""
    
    def test_basic_conversion(self):
        """Test converting a simple model to sparse."""
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )
        
        sparse_model, stats = convert_to_sparse_model(model, sparsity=0.5)
        
        assert 0.45 < stats["overall_sparsity"] < 0.55
        assert len(stats["layers"]) == 2  # Two Linear layers
    
    def test_exclude_layers(self):
        """Test layer exclusion during conversion."""
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.Linear(32, 16),
        )
        
        sparse_model, stats = convert_to_sparse_model(
            model, sparsity=0.5, exclude=["0"]
        )
        
        # Only one layer should be pruned
        assert len(stats["layers"]) == 1


class TestLotteryTicket:
    """Test Lottery Ticket Hypothesis pruning."""
    
    def test_reset_to_init(self):
        """Test that weights are reset to initial values."""
        model = nn.Linear(64, 32)
        init_state = {k: v.clone() for k, v in model.state_dict().items()}
        
        # "Train" the model (modify weights)
        model.weight.data += 1.0
        model.bias.data += 0.5
        
        # Apply lottery ticket pruning
        pruned, stats = lottery_ticket_prune(model, init_state, sparsity=0.5)
        
        # Non-zero weights should match initial values
        for i in range(model.weight.shape[0]):
            for j in range(model.weight.shape[1]):
                if model.weight[i, j] != 0:
                    assert model.weight[i, j] == init_state['weight'][i, j]


class TestGetPrunableLayers:
    """Test layer discovery."""
    
    def test_finds_linear_layers(self):
        """Test finding Linear layers."""
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.Dropout(0.1),
        )
        
        layers = get_prunable_layers(model)
        assert len(layers) == 2
    
    def test_nested_modules(self):
        """Test finding layers in nested modules."""
        model = nn.Sequential(
            nn.Sequential(nn.Linear(64, 32), nn.ReLU()),
            nn.Linear(32, 16),
        )
        
        layers = get_prunable_layers(model)
        assert len(layers) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
