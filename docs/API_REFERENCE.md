# API Reference

Quick reference for all public classes and functions.

---

## Core Layers

### DendriticLayer

```python
from neurallm.core import DendriticLayer

layer = DendriticLayer(
    in_features: int,           # Input dimension
    out_features: int,          # Output dimension (neurons)
    num_branches: int = 4,      # Branches per neuron
    mask_type: str = "contiguous",  # "contiguous" | "random" | "overlapping" | "learnable"
    spike_sharpness: float = 10.0,
    learnable_thresholds: bool = True,
    branch_threshold: float = 0.5,
    soma_threshold: float = 1.0,
    competitive: bool = False,  # Softmax gating between branches
    return_branch_info: bool = False,
)

# Forward: supports 2D and 3D input
output = layer(x)  # x: (batch, features) or (batch, seq, features)
```

### DynamicDendriticLayer

```python
from neurallm.core import DynamicDendriticLayer

layer = DynamicDendriticLayer(
    in_features: int,
    out_features: int,
    initial_branches: int = 4,
    max_branches: int = 16,
    min_branches: int = 2,
    grow_threshold: float = 0.8,
    prune_threshold: float = 0.05,
    ema_decay: float = 0.99,
)

output = layer(x)
stats = layer.maybe_grow_or_prune()  # {"grown": n, "pruned": m}
layer.get_stats()  # Utilization statistics
```

### HebbianDendriticLayer

```python
from neurallm.core import HebbianDendriticLayer

layer = HebbianDendriticLayer(
    in_features: int,
    out_features: int,
    hebbian_lr: float = 0.001,
    hebbian_decay: float = 0.0001,
    **dynamic_layer_kwargs
)

output = layer(x)
layer.apply_hebbian_update()  # Call after forward
```

---

## Models

### DendriticClassifier

```python
from neurallm.models import DendriticClassifier

model = DendriticClassifier(
    input_dim: int,
    hidden_dims: List[int],
    output_dim: int,
    branches_per_layer: Optional[List[int]] = None,
    mask_type: str = "contiguous",
    dropout: float = 0.0,
)

logits = model(x)  # x: (batch, input_dim)
```

### DendriticLLM

```python
from neurallm.models import DendriticLLM

model = DendriticLLM(
    vocab_size: int,
    dim: int = 512,
    num_layers: int = 6,
    num_heads: int = 8,
    max_seq_len: int = 2048,
    num_branches: int = 4,
    max_branches: int = 16,
    dropout: float = 0.0,
    dynamic: bool = True,
    tie_weights: bool = True,
)

logits = model(tokens)  # tokens: (batch, seq) -> (batch, seq, vocab)
loss, logits = model.forward_loss(tokens)
generated = model.generate(prompt, max_new_tokens=100, temperature=1.0)
model.maybe_evolve()  # Trigger architecture evolution
model.get_architecture_stats()  # Current architecture info
```

---

## Training

### DendriticTrainer

```python
from neurallm.training import DendriticTrainer

trainer = DendriticTrainer(
    model: nn.Module,
    optimizer: Optimizer,
    loss_fn: Optional[nn.Module] = None,
    scheduler: Optional[LRScheduler] = None,
    device: Optional[torch.device] = None,
    checkpoint_dir: Optional[str] = None,
)

trainer.set_sharpness_schedule(start=5.0, end=20.0, epochs=50)
trainer.train_epoch(train_loader, epoch)
trainer.validate(val_loader)
trainer.fit(train_loader, val_loader, epochs=50)
trainer.save_checkpoint("model.pt")
```

### DendriticLLMTrainer

```python
from neurallm.models import DendriticLLMTrainer

trainer = DendriticLLMTrainer(
    model: DendriticLLM,
    learning_rate: float = 1e-4,
    evolution_interval: int = 1000,
    device: Optional[torch.device] = None,
)

result = trainer.train_step(tokens)  # {"loss": float, "evolution": {...}}
```

---

## Loss Functions

```python
from neurallm.training.losses import (
    DendriticLoss,
    BranchDiversityLoss,
    ContrastiveBranchLoss,
    FocalLoss,
)

loss_fn = DendriticLoss(
    task_loss=nn.CrossEntropyLoss(),
    diversity_weight=0.01,
    sparsity_weight=0.001,
    threshold_weight=0.001,
)

loss = loss_fn(outputs, targets, branch_activations, model)
```

---

## Metrics

```python
from neurallm.training.metrics import (
    compute_accuracy,
    BranchUtilizationMetric,
    SpikeRateMetric,
    GradientMetric,
    MetricLogger,
)

# Top-k accuracy
acc = compute_accuracy(outputs, targets, top_k=1)

# Branch utilization tracking
util = BranchUtilizationMetric()
util.update(branch_spikes)
util.compute()  # {"mean_branch_activation": ..., "dead_branches": ...}

# Gradient monitoring
grad_metric = GradientMetric(model)
# ... training step ...
grad_metric.get_summary()
grad_metric.remove_hooks()  # Important: prevents memory leak
```

---

## Utilities

```python
from neurallm.utils.device import get_device, get_device_info

device = get_device()  # Auto-selects MPS > CUDA > CPU
info = get_device_info()  # {"device": "mps", "available": [...]}

from neurallm.core import DendriticConstants

DendriticConstants.DEFAULT_BRANCH_THRESHOLD  # 0.5
DendriticConstants.DEFAULT_SPIKE_SHARPNESS   # 10.0
DendriticConstants.DEFAULT_GROW_THRESHOLD    # 0.8
```

---

## Masks

```python
from neurallm.core.masks import (
    create_contiguous_mask,
    create_random_mask,
    create_overlapping_mask,
)

mask = create_contiguous_mask(num_branches=4, in_features=100)
# Shape: (4, 100), each row has 1s for its input subset
```
