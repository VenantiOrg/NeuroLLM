"""
Self-Learning Brain Module.

Provides auto-learning capabilities during chat:
- Hebbian updates for active branches
- Rebuttal detection for corrections
- Targeted gradient updates
- Single-file persistence
- Working memory for multi-step reasoning
- Scalable hierarchical brain architecture
- Neuromodulation (dopamine, serotonin, norepinephrine)
- Episodic memory for long-term storage
"""

from neurallm.brain.activation_tracker import ActivationTracker
from neurallm.brain.rebuttal_detector import detect_rebuttal
from neurallm.brain.working_memory import WorkingMemory, WorkingMemoryAttention
from neurallm.brain.scalable_brain import (
    HierarchicalBrain,
    BrainLobe,
    BrainRegion,
    NeuronCluster,
    DistributedBrain,
)
from neurallm.brain.neuromodulation import (
    NeuromodulationSystem,
    DopamineModulatedOptimizer,
)
from neurallm.brain.episodic_memory import (
    EpisodicMemory,
    EpisodicReplayBuffer,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurallm.brain.self_learning_llm import SelfLearningLLM

__all__ = [
    "SelfLearningLLM",
    "ActivationTracker",
    "detect_rebuttal",
    "WorkingMemory",
    "WorkingMemoryAttention",
    # Scalable architecture
    "HierarchicalBrain",
    "BrainLobe",
    "BrainRegion",
    "NeuronCluster",
    "DistributedBrain",
    # Neuromodulation (NEW)
    "NeuromodulationSystem",
    "DopamineModulatedOptimizer",
    # Episodic memory (NEW)
    "EpisodicMemory",
    "EpisodicReplayBuffer",
]


def __getattr__(name: str):
    if name == "SelfLearningLLM":
        from neurallm.brain.self_learning_llm import SelfLearningLLM
        return SelfLearningLLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

