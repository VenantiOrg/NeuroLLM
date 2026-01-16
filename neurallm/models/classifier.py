"""
Classification models using dendritic neurons.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import List, Optional, Literal

from neurallm.core.dendritic_layer import DendriticLayer, DendriticLayerWithRouter


class DendriticClassifier(nn.Module):
    """
    Multi-class classifier using dendritic layers.
    
    Architecture: Input → [Dendritic Layers]* → Output
    
    Each hidden layer uses dendritic neurons with configurable
    number of branches. The output layer is a standard linear
    layer (unless dendritic_output=True).
    
    Args:
        input_dim: Input feature dimension
        hidden_dims: List of hidden layer dimensions
        output_dim: Number of classes
        branches_per_layer: Number of branches for each layer
        mask_type: Input partitioning strategy
        dropout: Dropout probability between layers
        use_router: Use learned routing (true MoE)
        dendritic_output: Use dendritic layer for output
        
    Example:
        >>> model = DendriticClassifier(
        ...     input_dim=784,
        ...     hidden_dims=[256, 128],
        ...     output_dim=10,
        ...     branches_per_layer=[8, 4],
        ... )
        >>> x = torch.randn(32, 784)
        >>> logits = model(x)  # shape: (32, 10)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        branches_per_layer: Optional[List[int]] = None,
        mask_type: Literal["contiguous", "random", "overlapping"] = "contiguous",
        spike_sharpness: float = 10.0,
        dropout: float = 0.1,
        use_router: bool = False,
        dendritic_output: bool = False,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Default branches: 4 per layer
        if branches_per_layer is None:
            branches_per_layer = [4] * len(hidden_dims)
        
        assert len(branches_per_layer) == len(hidden_dims), \
            "branches_per_layer must match hidden_dims length"
        
        # Build layers
        layers = []
        dims = [input_dim] + hidden_dims
        
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if use_router:
                layer = DendriticLayerWithRouter(
                    in_features=in_dim,
                    out_features=out_dim,
                    num_branches=branches_per_layer[i],
                    top_k=2,
                    spike_sharpness=spike_sharpness,
                )
            else:
                layer = DendriticLayer(
                    in_features=in_dim,
                    out_features=out_dim,
                    num_branches=branches_per_layer[i],
                    mask_type=mask_type,
                    spike_sharpness=spike_sharpness,
                )
            
            layers.append(layer)
            
            # Add LayerNorm and Dropout between hidden layers
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        self.hidden_layers = nn.Sequential(*layers)
        
        # Output layer
        if dendritic_output:
            self.output_layer = DendriticLayer(
                in_features=hidden_dims[-1],
                out_features=output_dim,
                num_branches=2,
                mask_type=mask_type,
            )
        else:
            self.output_layer = nn.Linear(hidden_dims[-1], output_dim)
        
        # Store for analysis
        self.branches_per_layer = branches_per_layer
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Logits of shape (batch_size, output_dim)
        """
        # Flatten if needed (e.g., for image input)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        # Hidden layers with dendritic computation
        hidden = self.hidden_layers(x)
        
        # Output layer
        logits = self.output_layer(hidden)
        
        return logits
    
    def get_branch_activations(self, x: Tensor) -> List[Tensor]:
        """
        Get branch activations from each layer (for visualization).
        
        Args:
            x: Input tensor
            
        Returns:
            List of branch activation tensors, one per dendritic layer
        """
        activations = []
        
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        for layer in self.hidden_layers:
            if isinstance(layer, (DendriticLayer, DendriticLayerWithRouter)):
                branch_spikes = layer.get_branch_spikes(x)
                activations.append(branch_spikes)
                x = layer(x)
            else:
                x = layer(x)
        
        return activations


class DendriticBinaryClassifier(nn.Module):
    """
    Binary classifier optimized for single-neuron output.
    
    For binary classification, we can use a single dendritic neuron
    as the final decision maker, showcasing the MoE interpretation.
    
    Args:
        input_dim: Input feature dimension
        hidden_dims: Hidden layer dimensions
        num_branches: Branches for the final decision neuron
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [64, 32],
        num_branches: int = 4,
        mask_type: str = "contiguous",
    ):
        super().__init__()
        
        # Feature extraction layers
        feature_layers = []
        dims = [input_dim] + hidden_dims
        
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            feature_layers.append(
                DendriticLayer(
                    in_features=in_dim,
                    out_features=out_dim,
                    num_branches=4,
                    mask_type=mask_type,
                )
            )
            feature_layers.append(nn.Dropout(0.1))
        
        self.features = nn.Sequential(*feature_layers)
        
        # Single dendritic neuron for binary decision
        # This is the "Neuron as MoE" in action!
        self.decision = DendriticLayer(
            in_features=hidden_dims[-1],
            out_features=1,
            num_branches=num_branches,
            mask_type=mask_type,
        )
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Probability of positive class, shape (batch_size, 1)
        """
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        features = self.features(x)
        prob = self.decision(features)
        
        return prob


class DendriticAutoencoder(nn.Module):
    """
    Autoencoder with dendritic encoding/decoding.
    
    Useful for understanding what branches learn - we can
    analyze how different branches capture different features.
    
    Args:
        input_dim: Input dimension
        latent_dim: Latent space dimension
        hidden_dims: Encoder hidden dimensions
        num_branches: Branches per layer
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: List[int] = [256, 128],
        num_branches: int = 4,
    ):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        dims = [input_dim] + hidden_dims + [latent_dim]
        
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            encoder_layers.append(
                DendriticLayer(
                    in_features=in_dim,
                    out_features=out_dim,
                    num_branches=num_branches,
                )
            )
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder (standard linear for now)
        decoder_layers = []
        dims = [latent_dim] + hidden_dims[::-1] + [input_dim]
        
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            decoder_layers.append(nn.Linear(in_dim, out_dim))
            if out_dim != input_dim:
                decoder_layers.append(nn.ReLU())
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x: Tensor) -> Tensor:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.encoder(x)
    
    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)
    
    def forward(self, x: Tensor) -> Tensor:
        z = self.encode(x)
        recon = self.decode(z)
        return recon
