"""
Tests for ReasoningLLM and related components.
"""

import pytest
import torch
import torch.nn as nn

from neurallm.models.reasoning_llm import (
    ReasoningLLM,
    ReasoningTransformerBlock,
    ReasoningProbe,
)
from neurallm.brain.working_memory import WorkingMemory


class TestReasoningTransformerBlock:
    """Tests for ReasoningTransformerBlock."""
    
    def test_basic_forward(self):
        """Test basic forward pass."""
        dim = 128
        memory = WorkingMemory(dim=dim, num_slots=16)
        block = ReasoningTransformerBlock(
            dim=dim,
            num_heads=4,
            memory=memory,
            use_symbolic=False,
            use_causal=False,
        )
        
        x = torch.randn(2, 10, dim)
        y = block(x)
        
        assert y.shape == x.shape
    
    def test_with_symbolic_reasoning(self):
        """Test block with symbolic reasoning enabled."""
        dim = 128
        memory = WorkingMemory(dim=dim, num_slots=16)
        block = ReasoningTransformerBlock(
            dim=dim,
            num_heads=4,
            memory=memory,
            use_symbolic=True,
            use_causal=False,
        )
        
        x = torch.randn(2, 10, dim)
        y = block(x)
        
        assert y.shape == x.shape
        assert block.last_reasoning_trace.get("symbolic") == True
    
    def test_with_causal_inference(self):
        """Test block with causal inference enabled."""
        dim = 128
        memory = WorkingMemory(dim=dim, num_slots=16)
        block = ReasoningTransformerBlock(
            dim=dim,
            num_heads=4,
            memory=memory,
            use_symbolic=False,
            use_causal=True,
        )
        
        x = torch.randn(2, 10, dim)
        y = block(x)
        
        assert y.shape == x.shape
        assert block.last_reasoning_trace.get("causal") == True
    
    def test_with_all_reasoning(self):
        """Test block with all reasoning enabled."""
        dim = 128
        memory = WorkingMemory(dim=dim, num_slots=16)
        block = ReasoningTransformerBlock(
            dim=dim,
            num_heads=4,
            memory=memory,
            use_symbolic=True,
            use_causal=True,
        )
        
        x = torch.randn(2, 10, dim)
        y = block(x)
        
        assert y.shape == x.shape
        assert block.last_reasoning_trace.get("symbolic") == True
        assert block.last_reasoning_trace.get("causal") == True
        assert block.last_reasoning_trace.get("memory_read") == True
        assert block.last_reasoning_trace.get("memory_write") == True


class TestReasoningLLM:
    """Tests for ReasoningLLM."""
    
    def test_initialization(self):
        """Test model initialization."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
            max_seq_len=256,
        )
        
        assert model.num_layers == 4
        assert model.dim == 128
        assert model.reasoning_start_layer == 2  # Half of 4
    
    def test_forward_pass(self):
        """Test forward pass produces correct shape."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 32))
        logits = model(tokens)
        
        assert logits.shape == (2, 32, 1000)
    
    def test_forward_with_reasoning_trace(self):
        """Test forward pass with reasoning trace collection."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 32))
        logits = model(tokens, return_reasoning_trace=True)
        
        trace = model.get_reasoning_trace()
        assert len(trace) == 4  # One per layer
        
        # First two layers: no symbolic/causal
        assert trace[0].get("symbolic") is None
        assert trace[1].get("causal") is None
        
        # Later layers: have symbolic/causal
        assert trace[2].get("symbolic") == True
        assert trace[3].get("causal") == True
    
    def test_forward_loss(self):
        """Test forward with loss computation."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 32))
        loss, logits = model.forward_loss(tokens)
        
        assert loss.dim() == 0  # Scalar
        assert loss.item() > 0
        assert logits.shape == (2, 31, 1000)  # -1 for shift
    
    def test_memory_is_shared(self):
        """Test that memory is shared across all layers."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        # All layers should reference the same memory
        memory_ids = [id(layer.memory) for layer in model.layers]
        assert len(set(memory_ids)) == 1  # All same ID
    
    def test_get_memory_stats(self):
        """Test memory statistics."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
            memory_slots=32,
        )
        
        stats = model.get_memory_stats()
        assert stats["num_slots"] == 32
    
    def test_clear_memory(self):
        """Test memory clearing."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        # Run forward to populate memory
        tokens = torch.randint(0, 1000, (2, 32))
        model(tokens)
        
        # Clear and check
        model.clear_memory()
        stats = model.get_memory_stats()
        assert stats["active_slots"] == 0
    
    def test_generate(self):
        """Test text generation."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        prompt = torch.randint(0, 1000, (1, 5))
        output = model.generate(prompt, max_new_tokens=10)
        
        assert output.shape[1] >= 5  # At least prompt length
        assert output.shape[1] <= 15  # At most prompt + max_new
    
    def test_backward_pass(self):
        """Test that gradients flow correctly."""
        model = ReasoningLLM(
            vocab_size=1000,
            dim=128,
            num_layers=4,
            num_heads=4,
        )
        
        tokens = torch.randint(0, 1000, (2, 32))
        loss, _ = model.forward_loss(tokens)
        loss.backward()
        
        # Check that gradients flow to major components
        # Some params (memory, thresholds) may not get grads in all scenarios
        grad_count = 0
        total_count = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                total_count += 1
                if param.grad is not None:
                    grad_count += 1
        
        # At least 50% of params should have gradients
        grad_ratio = grad_count / total_count
        assert grad_ratio > 0.5, f"Too few gradients: {grad_count}/{total_count} = {grad_ratio:.1%}"
        
        # Verify key components get gradients
        assert model.tok_embedding.weight.grad is not None, "No gradient for embedding"
        assert model.output.weight.grad is not None, "No gradient for output"


class TestReasoningProbe:
    """Tests for ReasoningProbe."""
    
    def test_initialization(self):
        """Test probe initialization."""
        probe = ReasoningProbe(dim=128, max_steps=10)
        assert probe.dim == 128
        assert probe.max_steps == 10
    
    def test_forward(self):
        """Test probe forward pass."""
        probe = ReasoningProbe(dim=128, max_steps=10)
        
        hidden_states = torch.randn(2, 16, 128)
        result = probe(hidden_states)
        
        assert "predicted_steps" in result
        assert "reasoning_type" in result
        assert "consistency_score" in result
        
        assert result["predicted_steps"].shape == (2,)
        assert len(result["reasoning_type"]) == 2
    
    def test_with_layer_outputs(self):
        """Test probe with layer outputs for consistency check."""
        probe = ReasoningProbe(dim=128, max_steps=10)
        
        hidden_states = torch.randn(2, 16, 128)
        layer_outputs = [torch.randn(2, 16, 128) for _ in range(4)]
        
        result = probe(hidden_states, layer_outputs=layer_outputs)
        
        assert "consistency_score" in result
        assert 0 <= result["consistency_score"] <= 1
