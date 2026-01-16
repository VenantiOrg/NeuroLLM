"""
DendriticMLP: Multi-layer perceptron with dendritic neurons.

Drop-in replacement for standard MLP blocks, commonly used in
transformers and other architectures.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, List, Literal

from neurallm.core.dendritic_layer import DendriticLayer, DendriticLayerWithRouter


class DendriticMLP(nn.Module):
    """
    Multi-layer perceptron with dendritic computation.
    
    Standard MLP: Linear → Activation → Linear
    Dendritic MLP: DendriticLayer → DendriticLayer
    
    The dendritic layers have built-in non-linearity from the
    spike mechanism, so no separate activation is needed.
    
    Args:
        in_features: Input dimension
        hidden_features: Hidden dimension (default: 4 * in_features)
        out_features: Output dimension (default: in_features)
        num_branches: Branches per neuron
        dropout: Dropout probability
        use_router: If True, use learned routing (true MoE style)
        
    Example:
        >>> mlp = DendriticMLP(256, hidden_features=1024, num_branches=8)
        >>> x = torch.randn(32, 256)
        >>> y = mlp(x)  # shape: (32, 256)
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        num_branches: int = 4,
        mask_type: Literal["contiguous", "random", "overlapping"] = "contiguous",
        dropout: float = 0.0,
        use_router: bool = False,
    ):
        super().__init__()
        
        hidden_features = hidden_features or in_features * 4
        out_features = out_features or in_features
        
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        
        # Choose layer type
        if use_router:
            LayerClass = DendriticLayerWithRouter
            layer_kwargs = {"top_k": 2}
        else:
            LayerClass = DendriticLayer
            layer_kwargs = {"mask_type": mask_type}
        
        # First projection (expand)
        self.fc1 = LayerClass(
            in_features=in_features,
            out_features=hidden_features,
            num_branches=num_branches,
            **layer_kwargs,
        )
        
        # Second projection (contract)
        self.fc2 = LayerClass(
            in_features=hidden_features,
            out_features=out_features,
            num_branches=num_branches,
            **layer_kwargs,
        )
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch_size, in_features)
            
        Returns:
            Output of shape (batch_size, out_features)
        """
        x = self.fc1(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class GatedDendriticMLP(nn.Module):
    """
    Gated dendritic MLP, similar to GLU/SwiGLU but with dendritic gates.
    
    Uses one dendritic layer for the gate and one for the value,
    then element-wise multiplies.
    
    Architecture: 
        gate = DendriticLayer(x)
        value = DendriticLayer(x)
        output = gate * value → Project
    
    Args:
        in_features: Input dimension
        hidden_features: Hidden dimension
        out_features: Output dimension
        num_branches: Branches per neuron
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        num_branches: int = 4,
        mask_type: str = "contiguous",
        dropout: float = 0.0,
    ):
        super().__init__()
        
        hidden_features = hidden_features or in_features * 4
        out_features = out_features or in_features
        
        # Gate path
        self.gate = DendriticLayer(
            in_features=in_features,
            out_features=hidden_features,
            num_branches=num_branches,
            mask_type=mask_type,
        )
        
        # Value path
        self.value = DendriticLayer(
            in_features=in_features,
            out_features=hidden_features,
            num_branches=num_branches,
            mask_type=mask_type,
        )
        
        # Output projection (can be standard linear or dendritic)
        self.proj = nn.Linear(hidden_features, out_features)
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: Tensor) -> Tensor:
        gate = self.gate(x)
        value = self.value(x)
        
        # Gated activation
        hidden = gate * value
        hidden = self.dropout(hidden)
        
        return self.proj(hidden)


class DendriticMLPBlock(nn.Module):
    """
    Complete MLP block with normalization and residual connection.
    
    Standard pattern: Norm → MLP → Dropout → Residual
    
    Args:
        dim: Feature dimension
        mlp_ratio: Hidden dimension multiplier
        num_branches: Branches per neuron
        dropout: Dropout probability
        use_gated: Use gated MLP variant
    """
    
    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        num_branches: int = 4,
        dropout: float = 0.1,
        use_gated: bool = False,
    ):
        super().__init__()
        
        hidden_features = int(dim * mlp_ratio)
        
        self.norm = nn.LayerNorm(dim)
        
        if use_gated:
            self.mlp = GatedDendriticMLP(
                in_features=dim,
                hidden_features=hidden_features,
                out_features=dim,
                num_branches=num_branches,
                dropout=dropout,
            )
        else:
            self.mlp = DendriticMLP(
                in_features=dim,
                hidden_features=hidden_features,
                out_features=dim,
                num_branches=num_branches,
                dropout=dropout,
            )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm(x)
        x = self.mlp(x)
        x = self.dropout(x)
        return x + residual
