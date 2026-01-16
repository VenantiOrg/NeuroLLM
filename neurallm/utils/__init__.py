"""
Utility modules.
"""

from neurallm.utils.config import load_config, DendriticConfig
from neurallm.utils.device import get_device, device_info
from neurallm.utils.structured_sparsity import (
    apply_2_4_sparsity,
    compute_sparsity,
    magnitude_prune_,
    SparsityScheduler,
    PrunedLinear,
    convert_to_sparse_model,
    lottery_ticket_prune,
)

__all__ = [
    "load_config",
    "DendriticConfig",
    "get_device",
    "device_info",
    # Structured sparsity
    "apply_2_4_sparsity",
    "compute_sparsity",
    "magnitude_prune_",
    "SparsityScheduler",
    "PrunedLinear",
    "convert_to_sparse_model",
    "lottery_ticket_prune",
]
