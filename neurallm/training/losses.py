"""
Loss functions for dendritic networks.

Includes standard losses plus regularization terms specific to
dendritic architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, List


class DendriticLoss(nn.Module):
    """
    Composite loss function with dendritic-specific regularization.
    
    Combines:
    1. Task loss (cross-entropy for classification)
    2. Branch diversity regularization (encourage specialization)
    3. Sparsity regularization (encourage sparse branch activation)
    4. Threshold regularization (keep thresholds in reasonable range)
    
    Args:
        task_loss: Base loss function (default: CrossEntropyLoss)
        diversity_weight: Weight for branch diversity loss
        sparsity_weight: Weight for sparsity loss
        threshold_weight: Weight for threshold regularization
    """
    
    def __init__(
        self,
        task_loss: Optional[nn.Module] = None,
        diversity_weight: float = 0.01,
        sparsity_weight: float = 0.001,
        threshold_weight: float = 0.001,
    ):
        super().__init__()
        
        self.task_loss = task_loss or nn.CrossEntropyLoss()
        self.diversity_weight = diversity_weight
        self.sparsity_weight = sparsity_weight
        self.threshold_weight = threshold_weight
    
    def forward(
        self,
        outputs: Tensor,
        targets: Tensor,
        branch_activations: Optional[List[Tensor]] = None,
        model: Optional[nn.Module] = None,
    ) -> Tensor:
        """
        Compute total loss.
        
        Args:
            outputs: Model predictions
            targets: Ground truth labels
            branch_activations: Optional list of branch activations per layer
            model: Optional model for threshold regularization
            
        Returns:
            Total loss value
        """
        # Task loss
        loss = self.task_loss(outputs, targets)
        
        # Branch diversity loss
        if branch_activations is not None and self.diversity_weight > 0:
            div_loss = self._diversity_loss(branch_activations)
            loss = loss + self.diversity_weight * div_loss
        
        # Sparsity loss
        if branch_activations is not None and self.sparsity_weight > 0:
            sp_loss = self._sparsity_loss(branch_activations)
            loss = loss + self.sparsity_weight * sp_loss
        
        # Threshold regularization
        if model is not None and self.threshold_weight > 0:
            th_loss = self._threshold_loss(model)
            loss = loss + self.threshold_weight * th_loss
        
        return loss
    
    def _diversity_loss(self, branch_activations: List[Tensor]) -> Tensor:
        """
        Encourage different branches to activate for different inputs.
        
        Uses negative correlation between branch activation patterns.
        """
        total_loss = torch.tensor(0.0, device=branch_activations[0].device)
        
        for activations in branch_activations:
            # activations: (batch, neurons, branches)
            # Compute correlation between branches across batch
            batch_size = activations.shape[0]
            
            # Flatten neurons to get (batch, total_branches)
            flat = activations.view(batch_size, -1)
            
            # Normalize
            flat_norm = flat - flat.mean(dim=0, keepdim=True)
            flat_norm = flat_norm / (flat_norm.std(dim=0, keepdim=True) + 1e-8)
            
            # Correlation matrix
            corr = torch.mm(flat_norm.t(), flat_norm) / batch_size
            
            # Penalize high off-diagonal correlations
            # (ideally branches should be uncorrelated)
            eye = torch.eye(corr.shape[0], device=corr.device)
            off_diag = (corr * (1 - eye)).pow(2).mean()
            
            total_loss = total_loss + off_diag
        
        return total_loss / len(branch_activations)
    
    def _sparsity_loss(self, branch_activations: List[Tensor]) -> Tensor:
        """
        Encourage sparse branch activation (L1 regularization).
        """
        total_loss = torch.tensor(0.0, device=branch_activations[0].device)
        
        for activations in branch_activations:
            # L1 norm of activations (encourages sparsity)
            total_loss = total_loss + activations.abs().mean()
        
        return total_loss / len(branch_activations)
    
    def _threshold_loss(self, model: nn.Module) -> Tensor:
        """
        Regularize thresholds to stay in reasonable range [0.2, 0.8].
        """
        loss = torch.tensor(0.0, device=next(model.parameters()).device)
        count = 0
        
        for name, param in model.named_parameters():
            if "threshold" in name.lower():
                # Penalize thresholds outside [0.2, 0.8]
                low_penalty = F.relu(0.2 - param).pow(2).mean()
                high_penalty = F.relu(param - 0.8).pow(2).mean()
                loss = loss + low_penalty + high_penalty
                count += 1
        
        if count > 0:
            loss = loss / count
        
        return loss


class BranchDiversityLoss(nn.Module):
    """
    Standalone branch diversity loss.
    
    Encourages each branch to specialize on different input patterns
    by minimizing correlation between branch activations.
    """
    
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, branch_activations: Tensor) -> Tensor:
        """
        Compute diversity loss.
        
        Args:
            branch_activations: Tensor of shape (batch, neurons, branches)
            
        Returns:
            Scalar loss value
        """
        batch_size, num_neurons, num_branches = branch_activations.shape
        
        # Reshape to (batch, total_branches)
        flat = branch_activations.view(batch_size, -1)
        
        # Compute cosine similarity matrix
        flat_norm = F.normalize(flat, p=2, dim=0)
        similarity = torch.mm(flat_norm.t(), flat_norm)
        
        # We want low similarity between different branches
        # So we penalize high similarity
        eye = torch.eye(similarity.shape[0], device=similarity.device)
        off_diag_sim = similarity * (1 - eye)
        
        # Soft penalty on high similarity
        loss = torch.sigmoid(off_diag_sim / self.temperature).mean()
        
        return loss


class ContrastiveBranchLoss(nn.Module):
    """
    Contrastive loss for branch learning.
    
    Encourages same-class samples to have similar branch patterns
    and different-class samples to have different patterns.
    """
    
    def __init__(self, margin: float = 0.5, temperature: float = 0.1):
        super().__init__()
        self.margin = margin
        self.temperature = temperature
    
    def forward(
        self,
        branch_activations: Tensor,
        labels: Tensor,
    ) -> Tensor:
        """
        Compute contrastive loss.
        
        Args:
            branch_activations: (batch, neurons, branches)
            labels: (batch,) class labels
            
        Returns:
            Contrastive loss value
        """
        batch_size = branch_activations.shape[0]
        
        # Flatten branch activations
        flat = branch_activations.view(batch_size, -1)
        
        # Compute pairwise distances
        dist = torch.cdist(flat, flat, p=2)
        
        # Create label mask (1 if same class, 0 otherwise)
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        
        # Positive pairs: same class should be close
        pos_loss = (labels_eq.float() * dist).mean()
        
        # Negative pairs: different class should be far (with margin)
        neg_loss = ((~labels_eq).float() * F.relu(self.margin - dist)).mean()
        
        return pos_loss + neg_loss


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance.
    
    Useful when some classes are harder to learn than others.
    """
    
    def __init__(
        self,
        alpha: Optional[Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss
