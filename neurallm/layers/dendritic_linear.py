"""
DendriticLinear: Drop-in replacement for nn.Linear.

Provides a familiar interface while using dendritic computation
internally. Can be toggled between dendritic and standard modes
for comparison experiments.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Literal

from neurallm.core.dendritic_layer import DendriticLayer


class DendriticLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear using dendritic computation.
    
    Provides the same interface as nn.Linear but uses dendritic
    neurons internally. Can be switched to standard mode for
    A/B testing.
    
    Args:
        in_features: Size of each input sample
        out_features: Size of each output sample
        bias: If True, adds a learnable bias (handled by dendrites)
        num_branches: Number of dendritic branches per neuron
        mask_type: Input partitioning strategy
        dendritic_mode: If False, behaves like standard nn.Linear
        
    Example:
        >>> layer = DendriticLinear(784, 256, num_branches=8)
        >>> x = torch.randn(32, 784)
        >>> y = layer(x)  # shape: (32, 256)
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        num_branches: int = 4,
        mask_type: Literal["contiguous", "random", "overlapping", "learnable"] = "contiguous",
        spike_sharpness: float = 10.0,
        learnable_thresholds: bool = True,
        dendritic_mode: bool = True,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.dendritic_mode = dendritic_mode
        
        if dendritic_mode:
            self.dendritic = DendriticLayer(
                in_features=in_features,
                out_features=out_features,
                num_branches=num_branches,
                mask_type=mask_type,
                spike_sharpness=spike_sharpness,
                learnable_thresholds=learnable_thresholds,
            )
            # Scaling layer to match nn.Linear output range
            self.scale = nn.Parameter(torch.ones(out_features))
            self.shift = nn.Parameter(torch.zeros(out_features))
        else:
            self.linear = nn.Linear(in_features, out_features, bias=bias)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (*, in_features)
            
        Returns:
            Output of shape (*, out_features)
        """
        original_shape = x.shape[:-1]
        
        if len(original_shape) > 1:
            x = x.view(-1, self.in_features)
        
        if self.dendritic_mode:
            out = self.dendritic(x)
            # Scale from [0, 1] to arbitrary range
            out = out * self.scale + self.shift
        else:
            out = self.linear(x)
        
        if len(original_shape) > 1:
            out = out.view(*original_shape, self.out_features)
        
        return out
    
    def set_mode(self, dendritic: bool):
        """Switch between dendritic and standard modes."""
        if dendritic != self.dendritic_mode:
            raise ValueError(
                "Cannot switch modes after initialization. "
                "Create a new layer with the desired mode."
            )
    
    def extra_repr(self) -> str:
        mode = "dendritic" if self.dendritic_mode else "standard"
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"mode={mode}"
        )


class DendriticLinearWithSkip(nn.Module):
    """
    Dendritic linear with optional skip connection.
    
    Useful for building deeper networks where skip connections
    help gradient flow.
    
    Args:
        in_features: Input dimension
        out_features: Output dimension
        num_branches: Branches per neuron
        use_skip: If True and dimensions match, add skip connection
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_branches: int = 4,
        use_skip: bool = True,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        
        self.use_skip = use_skip and (in_features == out_features)
        
        self.dendritic = DendriticLinear(
            in_features=in_features,
            out_features=out_features,
            num_branches=num_branches,
            **kwargs,
        )
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        if use_skip and in_features != out_features:
            self.skip_proj = nn.Linear(in_features, out_features)
        else:
            self.skip_proj = None
    
    def forward(self, x: Tensor) -> Tensor:
        out = self.dendritic(x)
        out = self.dropout(out)
        
        if self.use_skip:
            if self.skip_proj is not None:
                x = self.skip_proj(x)
            out = out + x
        
        return out
