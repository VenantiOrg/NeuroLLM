"""
Extensive tests for BrainLLM - Complete Brain-Inspired Model.

Tests:
1. Model initialization
2. Forward pass and shapes
3. Brain state tracking
4. Memory integration
5. Pondering/recurrence
6. Generation
7. Gradient flow
"""

import pytest
import torch
import torch.nn as nn

from neurallm.models.brain_llm import (
    BrainLLM,
    RecurrentReasoningBlock,
    RMSNorm,
)


class TestRMSNorm:
    """Tests for RMSNorm."""
    
    def test_forward(self):
        """Test normalization."""
        norm = RMSNorm(dim=128)
        
        x = torch.randn(4, 10, 128)
        y = norm(x)
        
        assert y.shape == x.shape
    
    def test_normalization_effect(self):
        """Output should have more unit variance."""
        norm = RMSNorm(dim=128)
        
        x = torch.randn(4, 10, 128) * 10  # Large values
        y = norm(x)
        
        # RMS should be closer to 1
        rms = y.pow(2).mean(-1).sqrt()
        assert rms.mean().item() < 5  # Much smaller than input


class TestRecurrentReasoningBlock:
    """Tests for RecurrentReasoningBlock."""
    
    def test_initialization(self):
        """Test block initializes."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4)
        
        assert block.dim == 128
        assert block.max_iterations == 3
    
    def test_single_step(self):
        """Test single reasoning step."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4)
        
        x = torch.randn(4, 10, 128)
        y, confidence = block.single_step(x)
        
        assert y.shape == x.shape
        assert confidence.shape == (4, 1)
    
    def test_forward_default(self):
        """Test forward with default iterations."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4, max_iterations=3)
        
        x = torch.randn(4, 10, 128)
        y = block(x)
        
        assert y.shape == x.shape
        assert block.last_num_iterations == 3
    
    def test_forward_force_iterations(self):
        """Test forcing specific number of iterations."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4, max_iterations=5)
        
        x = torch.randn(4, 10, 128)
        y = block(x, force_iterations=2)
        
        assert block.last_num_iterations == 2
    
    def test_with_predictive(self):
        """Test with predictive coding enabled."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4, use_predictive=True)
        
        x = torch.randn(4, 10, 128)
        y = block(x)
        
        assert y.shape == x.shape
    
    def test_without_predictive(self):
        """Test without predictive coding."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4, use_predictive=False)
        
        x = torch.randn(4, 10, 128)
        y = block(x)
        
        assert y.shape == x.shape
    
    def test_confidence_tracking(self):
        """Test confidence is tracked."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4)
        
        x = torch.randn(4, 10, 128)
        block(x)
        
        assert 0 <= block.last_confidence <= 1
    
    def test_reset(self):
        """Test reset clears predictive state."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4, use_predictive=True)
        
        x = torch.randn(4, 10, 128)
        block(x)
        block.reset()
        
        assert block.predictive.prev_hidden is None
    
    def test_gradient_flow(self):
        """Test gradients flow through block."""
        block = RecurrentReasoningBlock(dim=128, num_heads=4)
        
        x = torch.randn(4, 10, 128, requires_grad=True)
        y = block(x)
        
        loss = y.sum()
        loss.backward()
        
        assert x.grad is not None


class TestBrainLLM:
    """Tests for BrainLLM."""
    
    def test_initialization(self):
        """Test model initializes."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        assert model.vocab_size == 1000
        assert model.dim == 128
        assert model.num_layers == 4
    
    def test_parameter_count(self):
        """Test model has expected parameter count."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        params = sum(p.numel() for p in model.parameters())
        assert params > 1_000_000  # Should be > 1M params
    
    def test_forward_shape(self):
        """Test forward produces correct shape."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (4, 16))
        logits = model(tokens)
        
        assert logits.shape == (4, 16, 1000)
    
    def test_forward_brain_state(self):
        """Test forward returns brain state."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (4, 16))
        logits, brain_state = model(tokens, return_brain_state=True)
        
        assert 'total_pondering_steps' in brain_state
        assert 'neuromod' in brain_state
        assert 'working_memory' in brain_state
        assert 'episodic_memory' in brain_state
    
    def test_forward_loss(self):
        """Test loss computation."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (4, 16))
        loss, logits = model.forward_loss(tokens)
        
        assert loss.dim() == 0  # Scalar
        assert loss.item() > 0
        assert logits.shape == (4, 15, 1000)  # -1 for shift
    
    def test_backward_pass(self):
        """Test backward pass works."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (4, 16))
        loss, _ = model.forward_loss(tokens)
        loss.backward()
        
        # Check some gradients exist
        assert model.tok_embedding.weight.grad is not None
    
    def test_neuromodulation_update(self):
        """Test neuromodulation updates."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        initial = model.neuromod.get_stats()
        
        result = model.update_neuromodulation(loss=2.0, reward=0.8)
        
        assert 'dopamine' in result
        assert 'effective_lr' in result
    
    def test_store_episode(self):
        """Test episodic storage."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        context = torch.randn(128)
        response = torch.randn(128)
        
        initial_count = model.episodic_memory.num_stored.item()
        model.store_episode(context, response, reward=1.0)
        new_count = model.episodic_memory.num_stored.item()
        
        assert new_count == initial_count + 1
    
    def test_consolidate_memories(self):
        """Test memory consolidation."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        # Store some memories
        for _ in range(5):
            model.store_episode(torch.randn(128), torch.randn(128), reward=1.0)
        
        # Should not raise
        model.consolidate_memories()
    
    def test_clear_memories(self):
        """Test clearing memories."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        # Forward to populate working memory
        tokens = torch.randint(0, 1000, (2, 16))
        model(tokens)
        
        model.clear_memories()
        
        # Should be cleared
        assert model.episodic_memory.num_stored.item() == 0
    
    def test_reset_layers(self):
        """Test resetting layers."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 16))
        model(tokens)
        
        model.reset_layers()
        
        # Should reset predictive states
        for layer in model.early_layers:
            if layer.use_predictive:
                assert layer.predictive.prev_hidden is None
    
    def test_get_brain_stats(self):
        """Test brain statistics."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        stats = model.get_brain_stats()
        
        assert 'neuromodulation' in stats
        assert 'working_memory' in stats
        assert 'episodic_memory' in stats
        assert stats['num_layers'] == 4
        assert stats['dim'] == 128
    
    def test_generate(self):
        """Test text generation."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        prompt = torch.randint(0, 1000, (1, 5))
        output = model.generate(prompt, max_new_tokens=10)
        
        assert output.shape[1] >= 5  # At least prompt length
        assert output.shape[1] <= 15  # At most prompt + max_new
    
    def test_generate_with_stop_token(self):
        """Test generation stops at stop token."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        prompt = torch.randint(0, 1000, (1, 5))
        # Use a common token as stop (might stop early if generated)
        output = model.generate(prompt, max_new_tokens=100, stop_token_id=0)
        
        # Should complete without error
        assert output.shape[0] == 1
    
    def test_pondering_varies(self):
        """Test that pondering can vary by input."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
            max_pondering_steps=3,
        )
        
        tokens = torch.randint(0, 1000, (2, 16))
        _, brain_state = model(tokens, return_brain_state=True)
        
        # Should have pondering in late layers
        assert brain_state['total_pondering_steps'] >= 2  # 2 late layers * 1+ iterations
    
    def test_working_memory_integration(self):
        """Test working memory is used during forward."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 16))
        model(tokens)
        
        # Working memory should have been written to
        stats = model.working_memory.get_stats()
        assert stats['total_writes'] > 0
    
    def test_weight_tying(self):
        """Test output weights are tied to embedding."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
            tie_weights=True,
        )
        
        assert model.output.weight is model.tok_embedding.weight
    
    def test_no_weight_tying(self):
        """Test weights can be untied."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
            tie_weights=False,
        )
        
        assert model.output.weight is not model.tok_embedding.weight


class TestBrainLLMIntegration:
    """Integration tests for BrainLLM."""
    
    def test_training_loop(self):
        """Test a simple training loop."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=2,  # Smaller for speed
            num_heads=4,
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        
        for _ in range(3):
            tokens = torch.randint(0, 1000, (2, 16))
            
            optimizer.zero_grad()
            loss, _ = model.forward_loss(tokens)
            loss.backward()
            optimizer.step()
            
            # Update neuromodulation
            model.update_neuromodulation(loss.item(), reward=0.5)
        
        # Should complete without error
    
    def test_all_mechanisms_active(self):
        """Test all brain mechanisms are active."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 16))
        logits, brain_state = model(tokens, return_brain_state=True)
        
        # Neuromodulation active
        assert 'dopamine' in brain_state['neuromod']
        
        # Working memory active
        assert brain_state['working_memory']['total_writes'] > 0
        
        # Pondering active
        assert brain_state['total_pondering_steps'] > 0
    
    def test_memory_persistence(self):
        """Test memories persist across forward passes."""
        model = BrainLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 16))
        
        # First forward
        model(tokens)
        
        # Store episode
        model.store_episode(torch.randn(128), torch.randn(128), reward=1.0)
        
        # Second forward
        model(tokens)
        
        # Episode should still be there
        assert model.episodic_memory.num_stored.item() == 1
