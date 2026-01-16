"""
Configuration management.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Literal
from pathlib import Path
import yaml


@dataclass
class DendriticConfig:
    """Configuration for dendritic neuron settings."""
    mask_type: Literal["contiguous", "random", "overlapping", "learnable"] = "contiguous"
    spike_sharpness: float = 10.0
    learnable_thresholds: bool = True
    branch_threshold_init: float = 0.5
    soma_threshold_init: float = 1.0


@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    architecture: str = "dendritic_classifier"
    input_dim: int = 784
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    output_dim: int = 10
    branches_per_layer: List[int] = field(default_factory=lambda: [8, 4])
    dendritic: DendriticConfig = field(default_factory=DendriticConfig)


@dataclass
class TrainingConfig:
    """Configuration for training."""
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    epochs: int = 50
    
    # Spike sharpness annealing
    anneal_sharpness: bool = True
    sharpness_start: float = 5.0
    sharpness_end: float = 20.0
    
    # Regularization
    diversity_weight: float = 0.01
    sparsity_weight: float = 0.001
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 10


@dataclass
class DeviceConfig:
    """Configuration for device selection."""
    prefer: str = "mps"
    fallback: str = "cpu"


@dataclass
class Config:
    """Complete configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)


def load_config(path: str) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        path: Path to YAML config file
        
    Returns:
        Config object
    """
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    
    config = Config()
    
    if "model" in data:
        model_data = data["model"]
        if "dendritic" in model_data:
            config.model.dendritic = DendriticConfig(**model_data.pop("dendritic"))
        config.model = ModelConfig(**model_data, dendritic=config.model.dendritic)
    
    if "training" in data:
        config.training = TrainingConfig(**data["training"])
    
    if "device" in data:
        config.device = DeviceConfig(**data["device"])
    
    return config


def save_config(config: Config, path: str):
    """Save configuration to YAML file."""
    import dataclasses
    
    def to_dict(obj):
        if dataclasses.is_dataclass(obj):
            return {k: to_dict(v) for k, v in dataclasses.asdict(obj).items()}
        return obj
    
    with open(path, "w") as f:
        yaml.dump(to_dict(config), f, default_flow_style=False)
