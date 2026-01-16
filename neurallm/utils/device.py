"""
Device utilities with Apple Silicon (MPS) support.
"""

import torch
from typing import Dict, Any


def get_device(prefer: str = "mps") -> torch.device:
    """
    Get the best available device.
    
    Priority: MPS (Apple Silicon) > CUDA > CPU
    
    Args:
        prefer: Preferred device ("mps", "cuda", "cpu")
        
    Returns:
        torch.device for the selected device
    """
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    elif prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def device_info() -> Dict[str, Any]:
    """
    Get information about available devices.
    
    Returns:
        Dictionary with device information
    """
    info = {
        "cpu": True,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "recommended": "cpu",
    }
    
    if torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9
        info["recommended"] = "cuda"
    
    if torch.backends.mps.is_available():
        info["recommended"] = "mps"
    
    return info


def move_to_device(data, device: torch.device):
    """
    Recursively move data to device.
    
    Handles tensors, lists, tuples, and dicts.
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(move_to_device(v, device) for v in data)
    else:
        return data


def memory_stats(device: torch.device) -> Dict[str, float]:
    """
    Get memory statistics for the device.
    
    Returns:
        Dictionary with memory stats in GB
    """
    if device.type == "cuda":
        return {
            "allocated_gb": torch.cuda.memory_allocated(device) / 1e9,
            "reserved_gb": torch.cuda.memory_reserved(device) / 1e9,
            "max_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        }
    elif device.type == "mps":
        # MPS doesn't have detailed memory stats yet
        return {
            "allocated_gb": torch.mps.current_allocated_memory() / 1e9
            if hasattr(torch.mps, "current_allocated_memory") else 0.0,
        }
    else:
        return {"allocated_gb": 0.0}


def get_optimal_dtype(device: torch.device) -> torch.dtype:
    """
    Get optimal dtype for the device.
    
    Uses float16 on CUDA for faster training, float32 elsewhere.
    
    Returns:
        torch.dtype for optimal performance
    """
    if device.type == "cuda":
        # Check if GPU supports efficient float16
        if torch.cuda.get_device_capability(device)[0] >= 7:
            return torch.float16  # Volta+ GPUs
        return torch.float32
    else:
        return torch.float32


def setup_cuda_optimizations():
    """
    Setup CUDA-specific optimizations for faster training.
    
    Call this once at the start of training.
    """
    if not torch.cuda.is_available():
        return
    
    # Enable TF32 for faster matmul on Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Enable cuDNN benchmark for consistent input sizes
    torch.backends.cudnn.benchmark = True
    
    print("CUDA optimizations enabled: TF32 + cuDNN benchmark")


def clear_memory(device: torch.device):
    """
    Clear GPU memory cache.
    
    Useful after processing large batches or between epochs.
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elif device.type == "mps":
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


def get_device_summary() -> str:
    """Get a human-readable device summary."""
    info = device_info()
    
    if info["cuda_available"]:
        return (
            f"CUDA: {info['cuda_device_name']} "
            f"({info['cuda_memory_gb']:.1f} GB)"
        )
    elif info["mps_available"]:
        return "MPS (Apple Silicon)"
    else:
        return "CPU"

