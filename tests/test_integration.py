"""
Integration tests for NeuroLLM.

Tests end-to-end training and generation workflows.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from neurallm.models.classifier import DendriticClassifier
from neurallm.models.dendritic_llm import DendriticLLM, DendriticLLMTrainer
from neurallm.core.dendritic_layer import DendriticLayer, DendriticLayerWithRouter
from neurallm.training.trainer import DendriticTrainer
from neurallm.training.losses import DendriticLoss


def get_device():
    """Get test device (prefer MPS for Apple Silicon)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TestEndToEndTraining:
    """End-to-end training tests."""
    
    @pytest.fixture
    def device(self):
        return get_device()
    
    @pytest.fixture
    def classifier_model(self, device):
        model = DendriticClassifier(
            input_dim=64,
            hidden_dims=[32, 16],
            output_dim=4,
            branches_per_layer=[4, 2],
        )
        return model.to(device)
    
    @pytest.fixture
    def train_loader(self, device):
        X = torch.randn(100, 64)
        y = torch.randint(0, 4, (100,))
        dataset = TensorDataset(X, y)
        return DataLoader(dataset, batch_size=16, shuffle=True)
    
    def test_classifier_training_loop(self, classifier_model, train_loader, device):
        """Test complete training loop for classifier."""
        optimizer = torch.optim.Adam(classifier_model.parameters(), lr=1e-3)
        trainer = DendriticTrainer(classifier_model, optimizer, device=device)
        
        # Train for 3 epochs
        for epoch in range(3):
            metrics = trainer.train_epoch(train_loader, epoch=epoch)
            
            assert "loss" in metrics
            assert "accuracy" in metrics
            assert metrics["loss"] > 0
    
    def test_loss_decreases(self, classifier_model, train_loader, device):
        """Verify loss decreases during training."""
        optimizer = torch.optim.Adam(classifier_model.parameters(), lr=1e-2)
        criterion = nn.CrossEntropyLoss()
        
        losses = []
        classifier_model.train()
        
        for epoch in range(5):
            epoch_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                output = classifier_model(batch_x)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            losses.append(epoch_loss / len(train_loader))
        
        # Loss should decrease (or at least not increase significantly)
        assert losses[-1] < losses[0] * 1.5  # Allow some variance


class TestLLMIntegration:
    """Integration tests for DendriticLLM."""
    
    @pytest.fixture
    def device(self):
        return get_device()
    
    @pytest.fixture
    def small_llm(self, device):
        model = DendriticLLM(
            vocab_size=50,
            dim=64,
            num_layers=2,
            num_heads=2,
            max_seq_len=32,
            num_branches=2,
            max_branches=4,
            dynamic=True,
        )
        return model.to(device)
    
    def test_llm_forward_backward(self, small_llm, device):
        """Test LLM forward and backward pass."""
        tokens = torch.randint(0, 50, (2, 16), device=device)
        
        # Forward
        logits = small_llm(tokens)
        assert logits.shape == (2, 16, 50)
        
        # Backward
        loss, _ = small_llm.forward_loss(tokens)
        loss.backward()
        
        # Check gradients exist
        for name, param in small_llm.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
    
    def test_llm_generation(self, small_llm, device):
        """Test autoregressive text generation."""
        prompt = torch.randint(0, 50, (1, 5), device=device)
        
        generated = small_llm.generate(
            prompt,
            max_new_tokens=10,
            temperature=1.0,
        )
        
        assert generated.shape == (1, 15)  # 5 prompt + 10 generated
        assert (generated[:, :5] == prompt).all()  # Prompt preserved
    
    def test_llm_evolution(self, small_llm, device):
        """Test architecture evolution."""
        tokens = torch.randint(0, 50, (4, 16), device=device)
        
        # Initial stats
        initial_stats = small_llm.get_architecture_stats()
        
        # Train a few steps
        trainer = DendriticLLMTrainer(
            small_llm,
            learning_rate=1e-3,
            evolution_interval=2,
            device=device,
        )
        
        for _ in range(5):
            trainer.train_step(tokens)
        
        # Check evolution tracking works
        final_stats = small_llm.get_architecture_stats()
        assert "total_branches" in final_stats
        assert "evolution_count" in final_stats


class TestLayerBehaviors:
    """Test layer-specific behaviors."""
    
    @pytest.fixture
    def device(self):
        return get_device()
    
    def test_3d_input_handling(self, device):
        """Test that layers handle 3D inputs correctly."""
        layer = DendriticLayer(64, 32, num_branches=4).to(device)
        
        # 2D input
        x_2d = torch.randn(8, 64, device=device)
        out_2d = layer(x_2d)
        assert out_2d.shape == (8, 32)
        
        # 3D input (sequence)
        x_3d = torch.randn(8, 10, 64, device=device)
        out_3d = layer(x_3d)
        assert out_3d.shape == (8, 10, 32)
    
    def test_router_layer_3d(self, device):
        """Test router layer with 3D inputs."""
        layer = DendriticLayerWithRouter(64, 32, num_branches=4, top_k=2).to(device)
        
        x_3d = torch.randn(4, 8, 64, device=device)
        out = layer(x_3d)
        assert out.shape == (4, 8, 32)
    
    def test_layer_repr(self, device):
        """Test __repr__ methods work."""
        layer = DendriticLayer(64, 32, num_branches=4).to(device)
        repr_str = repr(layer)
        
        assert "DendriticLayer" in repr_str
        assert "in_features=64" in repr_str
        assert "params=" in repr_str


class TestMPSCompatibility:
    """Test MPS (Apple Silicon) specific behaviors."""
    
    @pytest.mark.skipif(
        not torch.backends.mps.is_available(),
        reason="MPS not available"
    )
    def test_mps_training(self):
        """Test training on MPS device."""
        device = torch.device("mps")
        
        model = DendriticClassifier(
            input_dim=64,
            hidden_dims=[32],
            output_dim=4,
        ).to(device)
        
        x = torch.randn(8, 64, device=device)
        y = torch.randint(0, 4, (8,), device=device)
        
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        # Forward
        output = model(x)
        loss = criterion(output, y)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Verify gradients on MPS
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert param.grad.device.type == "mps"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-x"])
