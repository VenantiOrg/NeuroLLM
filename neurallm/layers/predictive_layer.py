from __future__ import annotations

"""
Predictive Coding Layer for Efficient Neural Processing.

Implements the predictive coding framework:
1. Each layer predicts the input to the next layer
2. Only prediction errors propagate (not full activations)
3. This is more efficient and biologically plausible

Reference:
- Rao & Ballard (1999) - Predictive coding in visual cortex
- Friston (2005) - Free energy principle
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, Tuple
import math


class PredictiveCodingLayer(nn.Module):
    """
    Layer that predicts its output and only propagates errors.
    
    The brain doesn't process all information equally - it predicts
    what's coming and only processes the unexpected (prediction errors).
    
    This implements:
    1. Top-down prediction of expected input
    2. Bottom-up error = actual - predicted
    3. Only errors propagate to next layer
    
    Args:
        dim: Hidden dimension
        prediction_steps: How many steps ahead to predict
        error_gain: Amplification of prediction errors
        learn_precision: If True, learn precision weights for errors
    """
    
    def __init__(
        self,
        dim: int = 512,
        prediction_steps: int = 1,
        error_gain: float = 1.0,
        learn_precision: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.prediction_steps = prediction_steps
        self.error_gain = error_gain
        self.learn_precision = learn_precision
        
        # Prediction network (generative model)
        self.predictor = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        
        # Error processor (recognition model)
        self.error_processor = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        
        # Precision weighting (learned attention to errors)
        if learn_precision:
            self.precision = nn.Sequential(
                nn.Linear(dim, dim // 4),
                nn.ReLU(),
                nn.Linear(dim // 4, dim),
                nn.Sigmoid(),
            )
        
        # Running state for prediction
        self.register_buffer('prev_hidden', None)
        self.register_buffer('prediction_error_history', torch.zeros(100))
        self.error_idx = 0
        
        # Layer normalization
        self.norm = nn.LayerNorm(dim)
    
    def predict(self, hidden: Tensor) -> Tensor:
        """
        Generate prediction of next input.
        
        Args:
            hidden: Current hidden state
            
        Returns:
            Predicted next state
        """
        return self.predictor(hidden)
    
    def compute_error(
        self,
        actual: Tensor,
        predicted: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute prediction error with precision weighting.
        
        Args:
            actual: Actual input received
            predicted: What we predicted
            
        Returns:
            (weighted_error, raw_error)
        """
        raw_error = actual - predicted
        
        if self.learn_precision:
            # Learn which errors are important
            precision = self.precision(actual)
            weighted_error = raw_error * precision
        else:
            weighted_error = raw_error
        
        return weighted_error * self.error_gain, raw_error
    
    def forward(
        self,
        x: Tensor,
        return_prediction: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict]:
        """
        Forward pass with predictive coding.
        
        Args:
            x: Input tensor (batch, seq, dim)
            return_prediction: If True, return prediction info
            
        Returns:
            Processed output (errors only, unless first call)
        """
        batch_size = x.shape[0]
        seq_len = x.shape[1] if x.dim() == 3 else 1
        
        # Handle 2D input
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        # Reset if shapes don't match (batch or seq length changed)
        should_reset = (
            self.prev_hidden is None or 
            self.prev_hidden.shape[0] != batch_size or
            self.prev_hidden.shape[1] != x.shape[1]
        )
        
        if should_reset:
            self.prev_hidden = torch.zeros_like(x)
            output = x
            prediction = torch.zeros_like(x)
            error = x
        else:
            # Generate prediction from previous state
            prediction = self.predict(self.prev_hidden)
            
            # Compute prediction error
            weighted_error, raw_error = self.compute_error(x, prediction)
            
            # Only process the error (efficient!)
            processed_error = self.error_processor(weighted_error)
            
            # Output = prediction + processed error
            output = prediction + processed_error
            error = raw_error
            
            # Track error magnitude
            error_magnitude = raw_error.abs().mean().item()
            self.prediction_error_history[self.error_idx % 100] = error_magnitude
            self.error_idx += 1
        
        # Update state for next prediction
        self.prev_hidden = x.detach()
        
        # Normalize output
        output = self.norm(output)
        
        if return_prediction:
            return output, {
                'prediction': prediction,
                'error': error,
                'error_magnitude': error.abs().mean().item(),
            }
        
        return output
    
    def reset(self):
        """Reset prediction state."""
        self.prev_hidden = None
        self.error_idx = 0
        self.prediction_error_history.zero_()
    
    def get_avg_prediction_error(self) -> float:
        """Get average prediction error."""
        if self.error_idx == 0:
            return 0.0
        count = min(self.error_idx, 100)
        return self.prediction_error_history[:count].mean().item()
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        return {
            'avg_prediction_error': self.get_avg_prediction_error(),
            'error_count': self.error_idx,
        }


class HierarchicalPredictiveCoding(nn.Module):
    """
    Multi-layer predictive coding with top-down predictions.
    
    Implements hierarchical predictive processing where:
    - Higher layers predict lower layer representations
    - Errors flow up, predictions flow down
    - Each level explains away variance from below
    
    Args:
        dims: List of dimensions for each level
        num_levels: Number of hierarchy levels
    """
    
    def __init__(
        self,
        dims: list = None,
        num_levels: int = 3,
        base_dim: int = 512,
    ):
        super().__init__()
        
        if dims is None:
            dims = [base_dim] * num_levels
        
        self.num_levels = num_levels
        self.dims = dims
        
        # Predictive layers at each level
        self.pred_layers = nn.ModuleList([
            PredictiveCodingLayer(dim=dims[i])
            for i in range(num_levels)
        ])
        
        # Top-down prediction projections (higher → lower)
        self.topdown_proj = nn.ModuleList([
            nn.Linear(dims[i + 1], dims[i])
            for i in range(num_levels - 1)
        ])
        
        # Bottom-up error projections (lower → higher)
        self.bottomup_proj = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1])
            for i in range(num_levels - 1)
        ])
    
    def forward(
        self,
        x: Tensor,
        num_iterations: int = 1,
    ) -> Tensor:
        """
        Forward pass with iterative inference.
        
        The brain iterates to minimize prediction error.
        
        Args:
            x: Input at lowest level
            num_iterations: How many iterations to run
            
        Returns:
            Output from highest level
        """
        # Initialize representations at each level
        representations = [x]
        for i in range(1, self.num_levels):
            proj = self.bottomup_proj[i - 1](representations[-1].mean(dim=1, keepdim=True))
            representations.append(proj.expand(-1, x.shape[1], -1))
        
        # Iterative inference
        for _ in range(num_iterations):
            # Bottom-up pass: compute errors
            errors = []
            for i in range(self.num_levels):
                if i == 0:
                    # First level: error from input
                    output, info = self.pred_layers[i](x, return_prediction=True)
                    errors.append(info['error'])
                else:
                    # Higher levels: error from prediction
                    topdown_pred = self.topdown_proj[i - 1](representations[i])
                    error = representations[i - 1] - topdown_pred
                    errors.append(error)
                    
                    # Update representation with error
                    output = self.pred_layers[i](representations[i] + error)
                    representations[i] = output
            
            # Top-down pass: update predictions
            for i in range(self.num_levels - 2, -1, -1):
                topdown_signal = self.topdown_proj[i](representations[i + 1])
                representations[i] = 0.8 * representations[i] + 0.2 * topdown_signal
        
        return representations[-1]
    
    def reset(self):
        """Reset all predictive layers."""
        for layer in self.pred_layers:
            layer.reset()


class PredictiveTransformerBlock(nn.Module):
    """
    Transformer block with predictive coding integration.
    
    Combines standard attention/MLP with predictive error processing.
    
    Args:
        dim: Hidden dimension
        num_heads: Attention heads
        use_predictive: Whether to use predictive coding
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
        use_predictive: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.use_predictive = use_predictive
        
        # Standard components
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Predictive coding layer
        if use_predictive:
            self.predictive = PredictiveCodingLayer(dim=dim)
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with optional predictive coding."""
        # Apply predictive coding first (filter out expected)
        if self.use_predictive:
            x, pred_info = self.predictive(x, return_prediction=True)
        
        # Standard transformer operations on filtered input
        # Attention
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        
        # MLP
        x = x + self.mlp(self.norm2(x))
        
        return x
    
    def reset(self):
        """Reset predictive state."""
        if self.use_predictive:
            self.predictive.reset()
