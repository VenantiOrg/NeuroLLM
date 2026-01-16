"""
Activation Tracker for Self-Learning.

Tracks which branches activated during forward pass,
so we know which ones to update when learning.
"""

import torch
from torch import Tensor
from typing import Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class ActivationRecord:
    """Record of branch activations for one forward pass."""
    layer_activations: Dict[int, Tensor] = field(default_factory=dict)
    input_cache: Dict[int, Tensor] = field(default_factory=dict)
    confidence: float = 0.0
    response_tokens: Optional[List[int]] = None


class ActivationTracker:
    """
    Tracks branch activations during inference.
    
    Used to determine which branches to update when learning.
    
    Usage:
        tracker = ActivationTracker()
        tracker.start_tracking()
        output = model(input)  # Hooks capture activations
        tracker.stop_tracking()
        active_branches = tracker.get_active_branches()
    """
    
    def __init__(self, threshold: float = 0.5):
        """
        Args:
            threshold: Activation level above which a branch is "active"
        """
        self.threshold = threshold
        self.current_record: Optional[ActivationRecord] = None
        self.history: List[ActivationRecord] = []
        self._hooks = []
        self._tracking = False
    
    def start_tracking(self):
        """Begin tracking activations."""
        self.current_record = ActivationRecord()
        self._tracking = True
    
    def stop_tracking(self):
        """Stop tracking and save record."""
        if self.current_record is not None:
            self.history.append(self.current_record)
            # Keep only last 10 records
            if len(self.history) > 10:
                self.history.pop(0)
        self._tracking = False
    
    def record_activation(self, layer_id: int, activations: Tensor, inputs: Tensor):
        """
        Record branch activations for a layer.
        
        Args:
            layer_id: Index of the layer
            activations: Branch activation values (batch, out_features)
            inputs: Input to the layer (batch, in_features)
        """
        if not self._tracking or self.current_record is None:
            return
        
        # Store mean activation per branch
        self.current_record.layer_activations[layer_id] = activations.detach().mean(dim=0)
        self.current_record.input_cache[layer_id] = inputs.detach().mean(dim=0)
    
    def record_confidence(self, confidence: float):
        """Record model's confidence in its response."""
        if self.current_record is not None:
            self.current_record.confidence = confidence
    
    def record_response(self, tokens: List[int]):
        """Record the generated response tokens."""
        if self.current_record is not None:
            self.current_record.response_tokens = tokens
    
    def get_active_branches(self, layer_id: int) -> List[int]:
        """
        Get indices of branches that activated above threshold.
        
        Args:
            layer_id: Which layer to check
            
        Returns:
            List of active branch indices
        """
        if not self.history:
            return []
        
        last_record = self.history[-1]
        if layer_id not in last_record.layer_activations:
            return []
        
        activations = last_record.layer_activations[layer_id]
        active = (activations > self.threshold).nonzero(as_tuple=True)[0]
        return active.tolist()
    
    def get_all_active_branches(self) -> Dict[int, List[int]]:
        """Get active branches for all layers from last forward pass."""
        if not self.history:
            return {}
        
        result = {}
        last_record = self.history[-1]
        for layer_id in last_record.layer_activations:
            result[layer_id] = self.get_active_branches(layer_id)
        return result
    
    def get_last_confidence(self) -> float:
        """Get confidence from last forward pass."""
        if not self.history:
            return 0.0
        return self.history[-1].confidence
    
    def get_last_inputs(self, layer_id: int) -> Optional[Tensor]:
        """Get cached inputs for Hebbian update."""
        if not self.history:
            return None
        last_record = self.history[-1]
        return last_record.input_cache.get(layer_id)
    
    def clear(self):
        """Clear all tracking history."""
        self.history.clear()
        self.current_record = None
