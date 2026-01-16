"""
Layer modules for easy network construction.
"""

from neurallm.layers.dendritic_linear import DendriticLinear
from neurallm.layers.dendritic_mlp import DendriticMLP
from neurallm.layers.dendritic_attention import DendriticAttention
from neurallm.layers.biological_mlp import (
    BiologicalDendriticMLP,
    DendriticBranch,
    SpatiallyOrganizedBrain,
)
from neurallm.layers.symbolic_layer import (
    SymbolicReasoningLayer,
    RuleEmbedding,
    LogicChainAttention,
    EntityRelationProjection,
    KnowledgeGraphLoader,
)
from neurallm.layers.causal_layer import (
    CausalInferenceLayer,
    CausalGraph,
    InterventionMechanism,
    CounterfactualGenerator,
)
from neurallm.layers.predictive_layer import (
    PredictiveCodingLayer,
    HierarchicalPredictiveCoding,
    PredictiveTransformerBlock,
)
from neurallm.layers.delta_residual import (
    DeltaOperator,
    DeltaResidualBlock,
    DDLAttentionResidual,
    DDLMLPResidual,
    AdaptiveDeltaResidual,
)
from neurallm.layers.parallel_verifier import (
    ParallelVerificationLayer,
    AdaptiveParallelVerifier,
    ReasoningBranch,
    CrossBranchAttention,
    BranchPruner,
    ConvergenceDetector,
)


__all__ = [
    # Dendritic layers
    "DendriticLinear",
    "DendriticMLP",
    "DendriticAttention",
    "BiologicalDendriticMLP",
    "DendriticBranch",
    "SpatiallyOrganizedBrain",
    # Symbolic reasoning
    "SymbolicReasoningLayer",
    "RuleEmbedding",
    "LogicChainAttention",
    "EntityRelationProjection",
    "KnowledgeGraphLoader",
    # Causal inference
    "CausalInferenceLayer",
    "CausalGraph",
    "InterventionMechanism",
    "CounterfactualGenerator",
    # Predictive coding (NEW)
    "PredictiveCodingLayer",
    "HierarchicalPredictiveCoding",
    "PredictiveTransformerBlock",
    # Deep Delta Learning (DDL)
    "DeltaOperator",
    "DeltaResidualBlock",
    "DDLAttentionResidual",
    "DDLMLPResidual",
    "AdaptiveDeltaResidual",
    # Parallel Verification (DeepMind-style)
    "ParallelVerificationLayer",
    "AdaptiveParallelVerifier",
    "ReasoningBranch",
    "CrossBranchAttention",
    "BranchPruner",
    "ConvergenceDetector",
]

