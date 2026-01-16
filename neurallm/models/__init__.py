"""
Model architectures using dendritic neurons.

Main model: NeuroLLM - The complete brain-inspired LLM
"""

from neurallm.models.classifier import DendriticClassifier
from neurallm.models.dendritic_llm import DendriticLLM, DendriticLLMTrainer
from neurallm.models.reasoning_llm import ReasoningLLM, ReasoningProbe
from neurallm.models.brain_llm import BrainLLM, RecurrentReasoningBlock
from neurallm.models.neuro_llm import NeuroLLM, NeuroBlock
from neurallm.models.pretrained_adapter import PretrainedAdapterLM

__all__ = [
    # Main model (recommended)
    "NeuroLLM",
    "NeuroBlock",
    # Legacy models
    "DendriticClassifier",
    "DendriticLLM",
    "DendriticLLMTrainer",
    "ReasoningLLM",
    "ReasoningProbe",
    "BrainLLM",
    "RecurrentReasoningBlock",
    "PretrainedAdapterLM",
]


