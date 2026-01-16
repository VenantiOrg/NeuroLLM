from __future__ import annotations

"""
Deep Delta Learning (DDL) - Rank-1 Householder Residual Connections.

Based on Zhang et al. (2026) "Deep Delta Learning" from Princeton/UCLA.

Key insight: Instead of additive residual connections (X_l+1 = X_l + F(X_l)),
DDL uses a geometric transformation via rank-1 Householder updates:

    X_l+1 = (I - β·k·k^T)·X_l + β·k·v^T

Where:
- k: Learned reflection direction (normalized)
- β: Scalar gate controlling the spectrum [0, 2]
- v: Value vector carrying new information

The Delta Operator A(X) = I - β·k·k^T has eigenvalues {1,...,1, 1-β}:
- β → 0: Identity (skip connection, signal preservation)
- β → 1: Orthogonal projection (forgetting, det→0)
- β → 2: Householder reflection (inversion, det→-1)

This enables modeling complex non-monotonic dynamics while preserving
stable training characteristics of gated residual architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple
import math


class DeltaOperator(nn.Module):
    """
    Rank-1 Householder perturbation of the identity matrix.
    
    Computes: A(X) = I - β·k·k^T
    
    Properties:
    - Eigenvalues: {1, 1, ..., 1, 1-β} (d-1 ones, one 1-β)
    - det(A) = 1-β
    - When β=0: Identity matrix
    - When β=1: Orthogonal projection onto k^⊥
    - When β=2: Householder reflection about k^⊥
    """
    
    def __init__(
        self,
        dim: int,
        init_beta: float = 0.1,  # Start close to identity
    ):
        super().__init__()
        self.dim = dim
        
        # Learnable components
        # k_proj: Projects input to reflection direction
        self.k_proj = nn.Linear(dim, dim, bias=False)
        
        # β_proj: Projects input to scalar gate
        self.beta_proj = nn.Linear(dim, 1, bias=True)
        
        # Initialize k_proj to produce near-uniform directions
        nn.init.orthogonal_(self.k_proj.weight)
        self.k_proj.weight.data *= 0.1
        
        # Initialize beta to produce init_beta after sigmoid*2
        # sigmoid(x) * 2 = init_beta => x = logit(init_beta/2)
        init_bias = math.log(init_beta / (2 - init_beta)) if init_beta < 2 else 0
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, init_bias)
    
    def forward(
        self,
        x: Tensor,
        return_components: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor, Tensor]:
        """
        Apply Delta Operator to input.
        
        Args:
            x: Input tensor (..., dim)
            return_components: If True, also return k and β
            
        Returns:
            Transformed tensor (..., dim)
            Optionally: (output, k, beta)
        """
        # Compute reflection direction k (normalized)
        k = self.k_proj(x)  # (..., dim)
        k = F.normalize(k, dim=-1, eps=1e-8)  # L2 normalize
        
        # Compute scalar gate β ∈ [0, 2]
        beta = torch.sigmoid(self.beta_proj(x)) * 2  # (..., 1)
        
        # Apply Delta Operator: (I - β·k·k^T)·x
        # = x - β·k·(k^T·x)
        # = x - β·k·(k·x summed over last dim)
        k_dot_x = (k * x).sum(dim=-1, keepdim=True)  # (..., 1)
        output = x - beta * k * k_dot_x  # (..., dim)
        
        if return_components:
            return output, k, beta
        return output
    
    def get_spectral_info(self, x: Tensor) -> dict:
        """
        Get spectral information about the operator for debugging.
        
        Args:
            x: Input tensor (..., dim)
            
        Returns:
            Dict with beta, determinant, and regime info
        """
        with torch.no_grad():
            _, k, beta = self.forward(x, return_components=True)
            
            # Determinant = 1 - β
            det = 1 - beta
            
            # Classify regime
            beta_mean = beta.mean().item()
            if beta_mean < 0.3:
                regime = "identity"
            elif beta_mean < 1.3:
                regime = "projection"
            else:
                regime = "reflection"
            
            return {
                "beta_mean": beta_mean,
                "beta_std": beta.std().item(),
                "det_mean": det.mean().item(),
                "regime": regime,
            }


class DeltaResidualBlock(nn.Module):
    """
    Residual block using Deep Delta Learning instead of additive skip.
    
    Standard ResNet: X_l+1 = X_l + F(X_l)
    DDL: X_l+1 = A(X_l)·X_l + β·k·v^T
    
    Where A(X) is the Delta Operator and v is the value from F(X).
    
    The key insight is that this couples:
    - Erasure: Projection onto k removes old information
    - Writing: Injection of v adds new information
    Both scaled by the same gate β, enabling selective rewriting.
    """
    
    def __init__(
        self,
        dim: int,
        init_beta: float = 0.1,
        use_value_projection: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.delta_op = DeltaOperator(dim, init_beta=init_beta)
        
        # Optional value projection (paper uses direct injection)
        self.use_value_projection = use_value_projection
        if use_value_projection:
            self.value_proj = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.value_proj.weight)  # Start as identity-like
    
    def forward(
        self,
        x: Tensor,
        residual: Tensor,
        return_info: bool = False,
    ) -> Tensor | Tuple[Tensor, dict]:
        """
        Apply DDL residual update.
        
        Args:
            x: Current hidden state (..., dim)
            residual: Output from sublayer (attention/MLP) (..., dim)
            return_info: If True, return debug info
            
        Returns:
            Updated hidden state (..., dim)
        """
        # Get Delta Operator components
        transformed, k, beta = self.delta_op(x, return_components=True)
        
        # Compute value vector
        if self.use_value_projection:
            v = self.value_proj(residual)
        else:
            v = residual
        
        # Apply DDL update: A(X)·X + β·k·v^T
        # The second term is: β·k·(k·v summed) but paper uses β·k·v^T
        # For vector case (not matrix): β·k·(v averaged/pooled)
        
        # Simple approach: β·k·(mean of v projected onto k direction)
        # This maintains the "write along k direction" semantics
        k_dot_v = (k * v).sum(dim=-1, keepdim=True)
        output = transformed + beta * k * k_dot_v
        
        # Alternative: Add residual directly scaled by beta
        # This is a softer version that still preserves gradients
        output = output + (1 - beta.mean()) * residual * 0.1  # Small residual for stability
        
        if return_info:
            info = {
                "beta": beta.detach(),
                "k_norm": k.norm(dim=-1).detach(),
                "residual_norm": residual.norm(dim=-1).detach(),
            }
            return output, info
        
        return output


class DDLAttentionResidual(nn.Module):
    """
    DDL-style residual connection specifically for attention layers.
    
    Uses the attention output's content to inform the reflection direction,
    enabling the model to selectively forget/rewrite based on what was attended.
    """
    
    def __init__(self, dim: int, init_beta: float = 0.1):
        super().__init__()
        self.delta_block = DeltaResidualBlock(dim, init_beta=init_beta)
    
    def forward(self, x: Tensor, attn_out: Tensor) -> Tensor:
        """
        Args:
            x: Pre-attention hidden state
            attn_out: Attention layer output
        """
        return self.delta_block(x, attn_out)


class DDLMLPResidual(nn.Module):
    """
    DDL-style residual connection specifically for MLP layers.
    
    The MLP output becomes the value vector, while the reflection
    direction is computed from the pre-MLP state.
    """
    
    def __init__(self, dim: int, init_beta: float = 0.1):
        super().__init__()
        self.delta_block = DeltaResidualBlock(dim, init_beta=init_beta)
    
    def forward(self, x: Tensor, mlp_out: Tensor) -> Tensor:
        """
        Args:
            x: Pre-MLP hidden state
            mlp_out: MLP layer output
        """
        return self.delta_block(x, mlp_out)


class AdaptiveDeltaResidual(nn.Module):
    """
    Adaptive DDL that can switch between standard residual and DDL.
    
    Uses a learned gate to interpolate:
    - gate=0: Standard residual (X + F(X))
    - gate=1: Full DDL
    
    This allows the model to use DDL where beneficial while falling
    back to proven residual connections for simpler transformations.
    """
    
    def __init__(
        self,
        dim: int,
        init_beta: float = 0.1,
        init_ddl_gate: float = 0.5,  # Start at 50% DDL
    ):
        super().__init__()
        self.dim = dim
        self.delta_block = DeltaResidualBlock(dim, init_beta=init_beta)
        
        # Learnable gate for DDL vs standard residual
        self.ddl_gate = nn.Linear(dim, 1, bias=True)
        init_bias = math.log(init_ddl_gate / (1 - init_ddl_gate)) if 0 < init_ddl_gate < 1 else 0
        nn.init.zeros_(self.ddl_gate.weight)
        nn.init.constant_(self.ddl_gate.bias, init_bias)
    
    def forward(
        self,
        x: Tensor,
        residual: Tensor,
        return_info: bool = False,
    ) -> Tensor | Tuple[Tensor, dict]:
        """
        Apply adaptive DDL/standard residual.
        """
        # Compute how much to use DDL
        gate = torch.sigmoid(self.ddl_gate(x))  # (..., 1)
        
        # DDL path
        ddl_out = self.delta_block(x, residual)
        
        # Standard residual path
        std_out = x + residual
        
        # Interpolate
        output = gate * ddl_out + (1 - gate) * std_out
        
        if return_info:
            info = {
                "ddl_gate": gate.detach(),
            }
            return output, info
        
        return output
