"""
NeuroLLM: Dendritic Mixture-of-Experts Neural Network

A biologically-inspired neural network architecture where each neuron
acts as a mini mixture-of-experts system with dendritic computation.
"""

__version__ = "0.1.0"

from neurallm.core import (
    DendriticNeuron,
    DendriticLayer,
    DendriticSpike,
    SomaticGate,
)
from neurallm.layers import DendriticLinear, DendriticMLP
from neurallm.models import DendriticClassifier

__all__ = [
    "DendriticNeuron",
    "DendriticLayer",
    "DendriticSpike",
    "SomaticGate",
    "DendriticLinear",
    "DendriticMLP",
    "DendriticClassifier",
]
