"""
Tests for training infrastructure.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from neurallm.models.classifier import DendriticClassifier
from neurallm.training.losses import DendriticLoss, BranchDiversityLoss
from neurallm.training.metrics import compute_accuracy, BranchUtilizationMetric, MetricLogger
from neurallm.training.trainer import DendriticTrainer


class TestLosses:
    """Test loss functions."""
    
    def test_dendritic_loss_basic(self):
        loss_fn = DendriticLoss()
        outputs = torch.randn(32, 10)
        targets = torch.randint(0, 10, (32,))
        
        loss = loss_fn(outputs, targets)
        assert loss.ndim == 0  # Scalar
        assert loss.item() >= 0
    
    def test_dendritic_loss_with_branch_activations(self):
        loss_fn = DendriticLoss(diversity_weight=0.01, sparsity_weight=0.001)
        outputs = torch.randn(32, 10)
        targets = torch.randint(0, 10, (32,))
        branch_activations = [torch.rand(32, 50, 4)]
        
        loss = loss_fn(outputs, targets, branch_activations=branch_activations)
        assert loss.item() >= 0
    
    def test_branch_diversity_loss(self):
        loss_fn = BranchDiversityLoss()
        activations = torch.rand(32, 50, 4)
        loss = loss_fn(activations)
        assert loss.ndim == 0
        assert loss.item() >= 0


class TestMetrics:
    """Test metric functions."""
    
    def test_accuracy_perfect(self):
        outputs = torch.eye(5)  # Perfect predictions
        targets = torch.arange(5)
        acc = compute_accuracy(outputs, targets)
        assert acc == 1.0
    
    def test_accuracy_random(self):
        outputs = torch.randn(100, 10)
        targets = torch.randint(0, 10, (100,))
        acc = compute_accuracy(outputs, targets)
        assert 0 <= acc <= 1
    
    def test_branch_utilization(self):
        metric = BranchUtilizationMetric()
        
        # Simulate some batches
        for _ in range(10):
            activations = torch.rand(32, 50, 4)
            metric.update(activations)
        
        stats = metric.compute()
        assert "mean_branch_activation" in stats
        assert "dead_branches" in stats
    
    def test_metric_logger(self):
        logger = MetricLogger()
        logger.update(loss=0.5, accuracy=0.8)
        logger.update(loss=0.3, accuracy=0.9)
        
        result = logger.compute()
        assert result["loss"] == 0.4  # Average
        assert result["accuracy"] == 0.85


class TestTrainer:
    """Test trainer functionality."""
    
    @pytest.fixture
    def simple_data(self):
        """Create simple synthetic data."""
        X = torch.randn(100, 784)
        y = torch.randint(0, 10, (100,))
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        return loader
    
    @pytest.fixture
    def model(self):
        return DendriticClassifier(
            input_dim=784,
            hidden_dims=[64, 32],
            output_dim=10,
            branches_per_layer=[4, 2],
        )
    
    def test_trainer_init(self, model):
        optimizer = torch.optim.Adam(model.parameters())
        trainer = DendriticTrainer(model, optimizer)
        assert trainer.model is model
    
    def test_train_epoch(self, model, simple_data):
        optimizer = torch.optim.Adam(model.parameters())
        trainer = DendriticTrainer(model, optimizer)
        
        metrics = trainer.train_epoch(simple_data, epoch=0)
        
        assert "loss" in metrics
        assert "accuracy" in metrics
    
    def test_validate(self, model, simple_data):
        optimizer = torch.optim.Adam(model.parameters())
        trainer = DendriticTrainer(model, optimizer)
        
        metrics = trainer.validate(simple_data)
        
        assert "loss" in metrics
        assert "accuracy" in metrics
    
    def test_sharpness_schedule(self, model):
        optimizer = torch.optim.Adam(model.parameters())
        trainer = DendriticTrainer(model, optimizer)
        trainer.set_sharpness_schedule(start=5.0, end=20.0, epochs=10)
        
        # Simulate sharpness update at different epochs
        trainer._update_sharpness(epoch=0)
        trainer._update_sharpness(epoch=5)
        trainer._update_sharpness(epoch=10)


class TestModels:
    """Test model architectures."""
    
    def test_classifier_forward(self):
        model = DendriticClassifier(
            input_dim=784,
            hidden_dims=[256, 128],
            output_dim=10,
        )
        x = torch.randn(32, 784)
        y = model(x)
        assert y.shape == (32, 10)
    
    def test_classifier_with_image_input(self):
        model = DendriticClassifier(
            input_dim=784,
            hidden_dims=[256, 128],
            output_dim=10,
        )
        # Image-like input (batch, 1, 28, 28)
        x = torch.randn(32, 1, 28, 28)
        y = model(x)
        assert y.shape == (32, 10)
    
    def test_classifier_branch_activations(self):
        model = DendriticClassifier(
            input_dim=784,
            hidden_dims=[256, 128],
            output_dim=10,
            branches_per_layer=[8, 4],
        )
        x = torch.randn(32, 784)
        activations = model.get_branch_activations(x)
        
        assert len(activations) == 2  # Two hidden layers
        assert activations[0].shape == (32, 256, 8)
        assert activations[1].shape == (32, 128, 4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
