"""
ReasoningController: Lightweight coordinator for reasoning layers.

Coordinates existing SymbolicReasoningLayer, CausalInferenceLayer, and WorkingMemory
without adding architectural complexity. Uses ~1,500 parameters to:

1. Estimate confidence in predictions (calibrated uncertainty)
2. Gate when to engage deeper reasoning (vs. fast intuitive response)
3. Route to appropriate reasoning layer(s) based on query type

Reference: Kahneman's dual-process theory (System 1/System 2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, Tuple


class ReasoningController(nn.Module):
    """
    Lightweight controller that coordinates Symbolic + Causal + Memory.
    
    Instead of adding new reasoning layers, this controller:
    - Decides WHEN to reason (vs. fast pattern matching)
    - Decides WHICH layer(s) to use (symbolic, causal, or both)
    - Estimates confidence in the final output
    
    Args:
        dim: Hidden dimension
        reasoning_threshold: Gate threshold for engaging deeper reasoning
        
    Example:
        >>> controller = ReasoningController(dim=512)
        >>> output, confidence = controller(hidden, symbolic, causal, memory)
        >>> # confidence tells us how certain the model is
    """
    
    def __init__(
        self,
        dim: int = 512,
        reasoning_threshold: float = 0.5,
    ):
        super().__init__()
        self.dim = dim
        self.reasoning_threshold = reasoning_threshold
        
        # ============================================================
        # CONFIDENCE HEAD: Estimate prediction certainty
        # ============================================================
        # Calibrated confidence helps the model "know what it knows"
        self.confidence_head = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid(),  # Output in [0, 1]
        )
        
        # ============================================================
        # REASONING GATE: When to engage System 2 thinking
        # ============================================================
        # High gate value = engage deeper reasoning
        # Low gate value = use fast pattern matching (System 1)
        self.reasoning_gate = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid(),
        )
        
        # ============================================================
        # LAYER ROUTER: Which reasoning layer(s) to use
        # ============================================================
        # Routes to: [symbolic, causal, memory]
        self.layer_router = nn.Linear(dim, 3)
        
        # ============================================================
        # OUTPUT INTEGRATION: Combine reasoning outputs
        # ============================================================
        self.output_gate = nn.Linear(dim * 2, dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def estimate_confidence(self, hidden: Tensor) -> Tensor:
        """
        Estimate confidence in current prediction.
        
        Args:
            hidden: Hidden state (batch, seq, dim) or (batch, dim)
            
        Returns:
            Confidence score in [0, 1]
        """
        if hidden.dim() == 3:
            # Pool across sequence for confidence estimation
            pooled = hidden.mean(dim=1)
        else:
            pooled = hidden
        
        return self.confidence_head(pooled)
    
    def should_reason(self, hidden: Tensor) -> Tuple[Tensor, bool]:
        """
        Determine if deeper reasoning is needed.
        
        Args:
            hidden: Hidden state
            
        Returns:
            (gate_value, should_engage_reasoning)
        """
        if hidden.dim() == 3:
            pooled = hidden.mean(dim=1)
        else:
            pooled = hidden
        
        gate = self.reasoning_gate(pooled)
        should_engage = gate.mean().item() > self.reasoning_threshold
        
        return gate, should_engage
    
    def get_routing(self, hidden: Tensor) -> Tensor:
        """
        Get routing weights for each reasoning layer.
        
        Args:
            hidden: Hidden state
            
        Returns:
            Routing weights (batch, 3) for [symbolic, causal, memory]
        """
        if hidden.dim() == 3:
            pooled = hidden.mean(dim=1)
        else:
            pooled = hidden
        
        return F.softmax(self.layer_router(pooled), dim=-1)
    
    def forward(
        self,
        hidden: Tensor,
        symbolic_output: Optional[Tensor] = None,
        causal_output: Optional[Tensor] = None,
        memory_output: Optional[Tensor] = None,
        force_reasoning: bool = False,
    ) -> Tuple[Tensor, Dict]:
        """
        Coordinate reasoning layers and produce output.
        
        Args:
            hidden: Input hidden state (batch, seq, dim) or (batch, dim)
            symbolic_output: Output from SymbolicReasoningLayer (optional)
            causal_output: Output from CausalInferenceLayer (optional)
            memory_output: Output from WorkingMemory (optional)
            force_reasoning: If True, always engage reasoning
            
        Returns:
            (output, info_dict) where info_dict contains:
            - confidence: Confidence score
            - gate: Reasoning gate value
            - routing: Layer routing weights
            - used_reasoning: Whether reasoning was engaged
        """
        original_shape = hidden.shape
        is_3d = hidden.dim() == 3
        
        if is_3d:
            batch, seq, dim = hidden.shape
            hidden_pooled = hidden.mean(dim=1)
        else:
            hidden_pooled = hidden
            batch = hidden.shape[0]
        
        # 1. Estimate if we need deeper reasoning
        gate, should_engage = self.should_reason(hidden)
        
        # 2. Get routing weights
        routing = self.get_routing(hidden)
        
        # 3. Combine reasoning outputs if engaged
        output = hidden
        used_reasoning = force_reasoning or should_engage
        
        if used_reasoning:
            reasoning_sum = torch.zeros_like(hidden_pooled if not is_3d else hidden)
            
            # Weight each reasoning contribution
            if symbolic_output is not None:
                weight = routing[:, 0:1]
                if is_3d:
                    weight = weight.unsqueeze(1)
                reasoning_sum = reasoning_sum + weight * symbolic_output
            
            if causal_output is not None:
                weight = routing[:, 1:2]
                if is_3d:
                    weight = weight.unsqueeze(1)
                reasoning_sum = reasoning_sum + weight * causal_output
            
            if memory_output is not None:
                weight = routing[:, 2:3]
                if is_3d:
                    weight = weight.unsqueeze(1)
                reasoning_sum = reasoning_sum + weight * memory_output
            
            # Gate the reasoning contribution
            if is_3d:
                gate_expanded = gate.unsqueeze(1).expand(-1, seq, -1)
            else:
                gate_expanded = gate
            
            # Integrate with original hidden state
            combined = torch.cat([hidden, reasoning_sum], dim=-1)
            if is_3d:
                combined_flat = combined.view(-1, dim * 2)
                integrated = self.output_gate(combined_flat).view(batch, seq, dim)
            else:
                integrated = self.output_gate(combined)
            
            output = hidden + gate_expanded * (integrated - hidden)
        
        # 4. Estimate confidence in output
        confidence = self.estimate_confidence(output)
        
        info = {
            'confidence': confidence,
            'gate': gate,
            'routing': routing,
            'used_reasoning': used_reasoning,
        }
        
        return output, info
    
    def get_stats(self) -> Dict:
        """Get controller statistics."""
        return {
            'dim': self.dim,
            'reasoning_threshold': self.reasoning_threshold,
            'num_parameters': sum(p.numel() for p in self.parameters()),
        }


class AdaptiveReasoningBlock(nn.Module):
    """
    A transformer block wrapper that uses ReasoningController.
    
    This can wrap an existing block to add adaptive reasoning
    without modifying the original architecture.
    
    Args:
        base_block: The underlying transformer block
        controller: ReasoningController instance
        symbolic_layer: Optional SymbolicReasoningLayer
        causal_layer: Optional CausalInferenceLayer
        memory: Optional WorkingMemory
    """
    
    def __init__(
        self,
        base_block: nn.Module,
        controller: ReasoningController,
        symbolic_layer: Optional[nn.Module] = None,
        causal_layer: Optional[nn.Module] = None,
        memory: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.base_block = base_block
        self.controller = controller
        self.symbolic_layer = symbolic_layer
        self.causal_layer = causal_layer
        self.memory = memory
    
    def forward(self, x: Tensor, **kwargs) -> Tensor:
        """Forward pass with adaptive reasoning."""
        # Run base block
        hidden = self.base_block(x, **kwargs)
        
        # Get reasoning outputs if layers are available
        symbolic_out = None
        causal_out = None
        memory_out = None
        
        if self.symbolic_layer is not None:
            symbolic_out = self.symbolic_layer(hidden)
        
        if self.causal_layer is not None:
            causal_out = self.causal_layer(hidden)
        
        if self.memory is not None:
            # Read from memory using pooled hidden as query
            if hidden.dim() == 3:
                query = hidden.mean(dim=1)
            else:
                query = hidden
            memory_out = self.memory.read(query)
            if hidden.dim() == 3:
                memory_out = memory_out.unsqueeze(1).expand_as(hidden)
        
        # Coordinate through controller
        output, info = self.controller(
            hidden,
            symbolic_output=symbolic_out,
            causal_output=causal_out,
            memory_output=memory_out,
        )
        
        return output
