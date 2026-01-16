"""
Trainer for dendritic networks.

Provides training loop with:
1. Spike sharpness annealing
2. Branch utilization monitoring
3. Gradient flow analysis
4. Checkpointing
"""

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Optional, Dict, Callable, List
from pathlib import Path
import json
from tqdm import tqdm

from neurallm.training.losses import DendriticLoss
from neurallm.training.metrics import (
    compute_accuracy,
    BranchUtilizationMetric,
    MetricLogger,
)


class DendriticTrainer:
    """
    Trainer for dendritic networks with MPS/CUDA/CPU support.
    
    Features:
    - Automatic device selection (MPS > CUDA > CPU)
    - Spike sharpness annealing during training
    - Branch utilization tracking
    - Checkpoint saving and loading
    - TensorBoard logging (optional)
    
    Args:
        model: The dendritic model to train
        optimizer: PyTorch optimizer
        loss_fn: Loss function (default: DendriticLoss)
        scheduler: Optional learning rate scheduler
        device: Device to use (auto-detected if None)
        checkpoint_dir: Directory for saving checkpoints
        log_dir: Directory for TensorBoard logs
        
    Example:
        >>> model = DendriticClassifier(784, [256, 128], 10)
        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        >>> trainer = DendriticTrainer(model, optimizer)
        >>> trainer.fit(train_loader, val_loader, epochs=50)
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        loss_fn: Optional[nn.Module] = None,
        scheduler: Optional[_LRScheduler] = None,
        device: Optional[torch.device] = None,
        checkpoint_dir: Optional[str] = None,
        log_dir: Optional[str] = None,
    ):
        # Auto-detect device
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        
        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn or DendriticLoss()
        self.scheduler = scheduler
        
        # Checkpointing
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard (optional)
        self.writer = None
        if log_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir)
            except ImportError:
                print("TensorBoard not available, skipping logging")
        
        # State
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        
        # Spike sharpness annealing state
        self.sharpness_schedule = None
    
    def set_sharpness_schedule(
        self,
        start: float = 5.0,
        end: float = 20.0,
        epochs: int = 50,
    ):
        """
        Configure spike sharpness annealing.
        
        Gradually increases sharpness from start to end over epochs,
        making spikes sharper as training progresses.
        """
        self.sharpness_schedule = {
            "start": start,
            "end": end,
            "epochs": epochs,
        }
    
    def _update_sharpness(self, epoch: int):
        """Update spike sharpness for all dendritic layers."""
        if self.sharpness_schedule is None:
            return
        
        progress = min(epoch / self.sharpness_schedule["epochs"], 1.0)
        current_sharpness = (
            self.sharpness_schedule["start"] +
            progress * (self.sharpness_schedule["end"] - self.sharpness_schedule["start"])
        )
        
        # Update all dendritic layers
        for module in self.model.modules():
            if hasattr(module, "spike_sharpness"):
                if isinstance(module.spike_sharpness, torch.Tensor):
                    module.spike_sharpness.fill_(current_sharpness)
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        self._update_sharpness(epoch)
        
        logger = MetricLogger()
        branch_metric = BranchUtilizationMetric()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            if hasattr(self.model, "reset_state"):
                self.model.reset_state()
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Check if model supports returning branch info
            if hasattr(self.model, "get_branch_activations"):
                outputs = self.model(inputs)
                branch_activations = self.model.get_branch_activations(inputs)
                loss = self.loss_fn(
                    outputs, targets,
                    branch_activations=branch_activations,
                    model=self.model,
                )
                # Update branch metrics
                for act in branch_activations:
                    branch_metric.update(act)
            else:
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Metrics
            acc = compute_accuracy(outputs, targets)
            logger.update(loss=loss.item(), accuracy=acc)
            
            # Update progress bar
            pbar.set_postfix(loss=loss.item(), acc=acc)
            
            # TensorBoard logging
            if self.writer:
                self.writer.add_scalar("train/loss", loss.item(), self.global_step)
                self.writer.add_scalar("train/accuracy", acc, self.global_step)
            
            self.global_step += 1
        
        # Compute epoch metrics
        metrics = logger.compute()
        metrics.update(branch_metric.compute())
        
        return metrics
    
    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
    ) -> Dict[str, float]:
        """
        Validate the model.
        
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        
        logger = MetricLogger()
        
        for inputs, targets in val_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            if hasattr(self.model, "reset_state"):
                self.model.reset_state()
            
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, targets)
            acc = compute_accuracy(outputs, targets)
            
            logger.update(loss=loss.item(), accuracy=acc)
        
        return logger.compute()
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        save_every: int = 10,
        early_stopping_patience: int = 0,
    ) -> Dict[str, List[float]]:
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            epochs: Number of epochs to train
            save_every: Save checkpoint every N epochs
            early_stopping_patience: Stop if no improvement for N epochs (0 = disabled)
            
        Returns:
            History dictionary with metrics per epoch
        """
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }
        
        patience_counter = 0
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self.train_epoch(train_loader, epoch)
            history["train_loss"].append(train_metrics["loss"])
            history["train_accuracy"].append(train_metrics["accuracy"])
            
            print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, "
                  f"train_acc={train_metrics['accuracy']:.4f}")
            
            # Validation
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                history["val_loss"].append(val_metrics["loss"])
                history["val_accuracy"].append(val_metrics["accuracy"])
                
                print(f"           val_loss={val_metrics['loss']:.4f}, "
                      f"val_acc={val_metrics['accuracy']:.4f}")
                
                # Check for improvement
                if val_metrics["loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["loss"]
                    patience_counter = 0
                    
                    # Save best model
                    if self.checkpoint_dir:
                        self.save_checkpoint("best.pt")
                else:
                    patience_counter += 1
                
                if self.writer:
                    self.writer.add_scalar("val/loss", val_metrics["loss"], epoch)
                    self.writer.add_scalar("val/accuracy", val_metrics["accuracy"], epoch)
            
            # Learning rate scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Checkpointing
            if self.checkpoint_dir and (epoch + 1) % save_every == 0:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")
            
            # Early stopping
            if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break
        
        # Close TensorBoard writer
        if self.writer:
            self.writer.close()
        
        return history
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        if self.checkpoint_dir is None:
            raise ValueError("checkpoint_dir not set")
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
        }
        
        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        if self.checkpoint_dir is None:
            raise ValueError("checkpoint_dir not set")
        
        path = self.checkpoint_dir / filename
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        
        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        print(f"Loaded checkpoint from {path}")
