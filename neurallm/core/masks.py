"""
Mask generation utilities for dendritic neurons.

Masks enforce sparse connectivity by determining which inputs
each dendritic branch can "see".
"""

import torch
from torch import Tensor
from typing import Literal, Optional
import math


def create_contiguous_mask(
    num_branches: int,
    num_inputs: int,
    device: Optional[torch.device] = None,
) -> Tensor:
    """
    Create a mask where each branch sees a contiguous chunk of inputs.
    
    Example for num_branches=4, num_inputs=12:
        Branch 0: [1,1,1,0,0,0,0,0,0,0,0,0]
        Branch 1: [0,0,0,1,1,1,0,0,0,0,0,0]
        Branch 2: [0,0,0,0,0,0,1,1,1,0,0,0]
        Branch 3: [0,0,0,0,0,0,0,0,0,1,1,1]
    
    Args:
        num_branches: Number of dendritic branches
        num_inputs: Total input dimension
        device: Target device for the mask
        
    Returns:
        Binary mask of shape (num_branches, num_inputs)
    """
    mask = torch.zeros(num_branches, num_inputs, device=device)
    chunk_size = num_inputs // num_branches
    remainder = num_inputs % num_branches
    
    start = 0
    for i in range(num_branches):
        # Distribute remainder across first few branches
        extra = 1 if i < remainder else 0
        end = start + chunk_size + extra
        mask[i, start:end] = 1.0
        start = end
    
    return mask


def create_random_mask(
    num_branches: int,
    num_inputs: int,
    inputs_per_branch: Optional[int] = None,
    overlap: bool = False,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """
    Create a mask where each branch sees a random subset of inputs.
    
    Args:
        num_branches: Number of dendritic branches
        num_inputs: Total input dimension
        inputs_per_branch: Inputs each branch sees (default: num_inputs // num_branches)
        overlap: If False, each input goes to exactly one branch (partitioning)
                 If True, inputs can go to multiple branches
        device: Target device for the mask
        generator: Optional random generator for reproducibility
        
    Returns:
        Binary mask of shape (num_branches, num_inputs)
    """
    if inputs_per_branch is None:
        inputs_per_branch = num_inputs // num_branches
    
    mask = torch.zeros(num_branches, num_inputs, device=device)
    
    if overlap:
        # Each branch independently selects random inputs
        for i in range(num_branches):
            indices = torch.randperm(num_inputs, generator=generator)[:inputs_per_branch]
            mask[i, indices] = 1.0
    else:
        # Partition: each input goes to exactly one branch
        all_indices = torch.randperm(num_inputs, generator=generator)
        for i in range(num_branches):
            start = i * inputs_per_branch
            end = start + inputs_per_branch
            if end <= num_inputs:
                mask[i, all_indices[start:end]] = 1.0
        
        # Handle remaining inputs by distributing to branches
        remaining_start = num_branches * inputs_per_branch
        for idx, input_idx in enumerate(all_indices[remaining_start:]):
            mask[idx % num_branches, input_idx] = 1.0
    
    return mask


def create_overlapping_mask(
    num_branches: int,
    num_inputs: int,
    overlap_ratio: float = 0.25,
    device: Optional[torch.device] = None,
) -> Tensor:
    """
    Create a mask with overlapping receptive fields between adjacent branches.
    
    This mimics biological dendritic trees where nearby branches may share
    some synaptic inputs.
    
    Args:
        num_branches: Number of dendritic branches
        num_inputs: Total input dimension
        overlap_ratio: Fraction of overlap between adjacent branches (0.0 to 0.5)
        device: Target device for the mask
        
    Returns:
        Binary mask of shape (num_branches, num_inputs)
    """
    overlap_ratio = max(0.0, min(0.5, overlap_ratio))
    
    mask = torch.zeros(num_branches, num_inputs, device=device)
    
    # Calculate base chunk size and overlap size
    base_chunk = num_inputs / num_branches
    overlap_size = int(base_chunk * overlap_ratio)
    
    for i in range(num_branches):
        # Calculate center position for this branch
        center = (i + 0.5) * base_chunk
        
        # Calculate start and end with overlap
        half_width = base_chunk / 2 + overlap_size
        start = max(0, int(center - half_width))
        end = min(num_inputs, int(center + half_width))
        
        mask[i, start:end] = 1.0
    
    return mask


def create_learnable_mask(
    num_branches: int,
    num_inputs: int,
    init_type: Literal["contiguous", "random", "overlapping"] = "contiguous",
    device: Optional[torch.device] = None,
) -> Tensor:
    """
    Create a soft mask that can be learned during training.
    
    Initialized from a hard mask pattern, but values are continuous [0, 1]
    to allow gradient flow for mask learning.
    
    Args:
        num_branches: Number of dendritic branches
        num_inputs: Total input dimension
        init_type: Initial mask pattern
        device: Target device for the mask
        
    Returns:
        Soft mask of shape (num_branches, num_inputs) with values in [0, 1]
    """
    if init_type == "contiguous":
        hard_mask = create_contiguous_mask(num_branches, num_inputs, device)
    elif init_type == "random":
        hard_mask = create_random_mask(num_branches, num_inputs, device=device)
    elif init_type == "overlapping":
        hard_mask = create_overlapping_mask(num_branches, num_inputs, device=device)
    else:
        raise ValueError(f"Unknown init_type: {init_type}")
    
    # Convert to soft mask with some noise for gradient flow
    # Active connections start near 1.0, inactive near 0.0
    soft_mask = hard_mask * 0.9 + 0.05 + torch.randn_like(hard_mask) * 0.02
    return soft_mask.clamp(0.0, 1.0)


def get_mask_coverage(mask: Tensor) -> dict:
    """
    Analyze mask coverage statistics.
    
    Args:
        mask: Binary or soft mask of shape (num_branches, num_inputs)
        
    Returns:
        Dictionary with coverage statistics
    """
    num_branches, num_inputs = mask.shape
    
    # Binarize for analysis (threshold at 0.5 for soft masks)
    binary_mask = (mask > 0.5).float()
    
    inputs_per_branch = binary_mask.sum(dim=1)
    branches_per_input = binary_mask.sum(dim=0)
    
    return {
        "num_branches": num_branches,
        "num_inputs": num_inputs,
        "avg_inputs_per_branch": inputs_per_branch.mean().item(),
        "min_inputs_per_branch": inputs_per_branch.min().item(),
        "max_inputs_per_branch": inputs_per_branch.max().item(),
        "avg_branches_per_input": branches_per_input.mean().item(),
        "uncovered_inputs": (branches_per_input == 0).sum().item(),
        "coverage_ratio": (branches_per_input > 0).float().mean().item(),
    }
