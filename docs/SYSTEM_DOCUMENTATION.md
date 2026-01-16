# NeuroLLM System Documentation

## Overview

NeuroLLM implements **Dendritic Mixture-of-Experts** - a biologically-inspired neural network architecture where each neuron is a mini mixture-of-experts system. This document explains the core concepts, architecture, and how everything works together.

---

## 1. Core Concept: Why Dendritic Neurons?

### The Problem with Standard Neurons

A standard artificial neuron computes: `output = σ(Σ wᵢxᵢ + b)`

This is a **linear separator** - it can only draw one decision boundary. A single perceptron **cannot solve XOR** because XOR requires two decision boundaries.

### The Biological Insight

Real neurons have complex **dendritic trees** with thousands of branches. Each branch:
- Receives a **subset** of inputs
- Has its own **local non-linearity** (dendritic spike)
- Can independently detect patterns

The soma (cell body) then **integrates** signals from all branches.

### Our Solution: Dendritic Neurons

```
Standard Neuron:
    All inputs → Single weighted sum → Single activation → Output

Dendritic Neuron:
    Input subset₁ → Branch₁ → Spike₁ ─┐
    Input subset₂ → Branch₂ → Spike₂ ─┼→ Soma (integration) → Output
    Input subset₃ → Branch₃ → Spike₃ ─┘
```

**Result**: A single dendritic neuron can solve XOR (proven in our experiments).

---

## 2. Architecture Components

### 2.1 DendriticLayer

The core building block. Drop-in replacement for `nn.Linear`.

```python
DendriticLayer(
    in_features=784,      # Input dimension
    out_features=256,     # Number of neurons
    num_branches=8,       # Branches per neuron
    mask_type="contiguous",  # How to partition inputs
    learnable_thresholds=True,
)
```

**How it works:**

1. **Input Partitioning**: Inputs are split among branches via a mask
   - `contiguous`: Sequential chunks (features 0-97 → branch 1, 98-195 → branch 2, ...)
   - `random`: Random assignment
   - `overlapping`: Branches share some inputs

2. **Branch Computation**: Each branch computes:
   ```
   activity = Σ masked_wᵢxᵢ + b
   spike = σ((activity - threshold) × sharpness)
   ```

3. **Somatic Integration**:
   ```
   soma_potential = Σ spikes
   output = σ(soma_potential - soma_threshold)
   ```

### 2.2 DynamicDendriticLayer

Self-evolving layer that **grows and prunes branches** during training.

```python
DynamicDendriticLayer(
    in_features=512,
    out_features=256,
    initial_branches=4,   # Start with 4
    max_branches=16,      # Can grow up to 16
    grow_threshold=0.8,   # Grow when utilization > 80%
    prune_threshold=0.05, # Prune when utilization < 5%
)
```

**Self-evolution mechanism:**

```
                    ┌─────────────────────────────┐
                    │    Track Utilization (EMA)  │
                    └──────────────┬──────────────┘
                                   ▼
                    ┌─────────────────────────────┐
                    │   Check Every N Steps       │
                    └──────────────┬──────────────┘
                                   ▼
              ┌────────────────────┴────────────────────┐
              ▼                                         ▼
    ┌─────────────────┐                     ┌─────────────────┐
    │ Avg Util > 80%  │                     │ Branch Util < 5%│
    │   → GROW        │                     │   → PRUNE       │
    └─────────────────┘                     └─────────────────┘
```

### 2.3 DendriticAttention

Self-attention with dendritic properties:

- **Per-head thresholds**: Each attention head has learnable relevance thresholds
- **Sparse attention**: Only strong attention connections "spike"
- **Causal masking**: For autoregressive language modeling

### 2.4 DendriticLLM

Complete language model with self-evolving architecture:

```
┌─────────────────────────────────────────────────────────┐
│                    DendriticLLM                         │
├─────────────────────────────────────────────────────────┤
│  Token Embedding                                        │
│       ↓                                                 │
│  ┌─────────────────────────────────────────────────┐   │
│  │  DendriticTransformerBlock × N                   │   │
│  │  ├── RMSNorm → DendriticAttention → Residual    │   │
│  │  └── RMSNorm → DynamicDendriticMLP → Residual   │   │
│  └─────────────────────────────────────────────────┘   │
│       ↓                                                 │
│  RMSNorm → Output Projection → Logits                   │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Key Innovations

### 3.1 Differentiable Spikes

Biological neurons have hard step-function spikes. We use a **differentiable approximation**:

```python
spike = sigmoid((activity - threshold) × sharpness)
```

- `sharpness = 1`: Smooth sigmoid
- `sharpness = 20`: Nearly step-function

**Sharpness Annealing**: Start with low sharpness (easy gradients), increase during training (sharper decisions).

### 3.2 Learnable Thresholds

Both branch and soma thresholds are **learnable parameters**:

```python
self.branch_thresholds = nn.Parameter(torch.full((out, branches), 0.5))
self.soma_thresholds = nn.Parameter(torch.full((out,), 1.0))
```

This allows each neuron to learn its own activation sensitivity.

### 3.3 Neurogenesis (Branch Growing)

Inspired by biological neurogenesis:

1. Track **branch utilization** via exponential moving average
2. When average utilization > 80% → network is overloaded
3. **Spawn new branch** with fresh weights
4. Unused branches (utilization < 5%) are **pruned**

### 3.4 Hebbian Learning (Optional)

"Neurons that fire together, wire together"

```python
# After each forward pass:
Δw = η × pre_activity × post_activity
weights += Δw
```

This provides **local learning signals** in addition to backprop.

---

## 4. Training

### 4.1 Loss Functions

```python
DendriticLoss(
    task_loss=CrossEntropyLoss(),
    diversity_weight=0.01,    # Encourage different branch specialization
    sparsity_weight=0.001,    # Encourage sparse activation
    threshold_weight=0.001,   # Keep thresholds in valid range
)
```

**Diversity Loss**: Minimizes correlation between branch activations → each branch specializes.

**Sparsity Loss**: L1 regularization on activations → promotes sparse routing.

### 4.2 Trainer Features

```python
trainer = DendriticTrainer(model, optimizer)
trainer.set_sharpness_schedule(start=5.0, end=20.0, epochs=50)
trainer.fit(train_loader, val_loader)
```

- Automatic MPS/CUDA/CPU selection
- Spike sharpness annealing
- Branch utilization monitoring
- Checkpointing

---

## 5. Usage Examples

### Simple Classification

```python
from neurallm.models import DendriticClassifier

model = DendriticClassifier(
    input_dim=784,
    hidden_dims=[256, 128],
    output_dim=10,
    branches_per_layer=[8, 4],
)

# Standard PyTorch training loop
output = model(x)
loss = criterion(output, y)
loss.backward()
optimizer.step()
```

### Self-Learning LLM

```python
from neurallm.models import DendriticLLM, DendriticLLMTrainer

model = DendriticLLM(
    vocab_size=32000,
    dim=512,
    num_layers=6,
    num_branches=4,
    max_branches=16,
    dynamic=True,
)

trainer = DendriticLLMTrainer(model, evolution_interval=1000)

for batch in data_loader:
    result = trainer.train_step(batch)
    # Architecture automatically evolves!
    
# Generate text
output = model.generate(prompt, max_new_tokens=100)
```

---

## 6. File Structure

```
neurallm/
├── core/
│   ├── base_layer.py         # BaseDendriticLayer, DendriticConstants
│   ├── dendritic_layer.py    # DendriticLayer, DendriticLayerWithRouter
│   ├── dynamic_layer.py      # DynamicDendriticLayer, HebbianDendriticLayer
│   ├── dendritic_neuron.py   # Single neuron implementations
│   ├── activations.py        # DendriticSpike, SomaticGate
│   └── masks.py              # Input partitioning utilities
├── layers/
│   ├── dendritic_linear.py   # Drop-in Linear replacement
│   ├── dendritic_mlp.py      # MLP with dendritic layers
│   └── dendritic_attention.py # Attention with dendritic properties
├── models/
│   ├── classifier.py         # DendriticClassifier, Autoencoder
│   └── dendritic_llm.py      # Full LLM with self-evolution
├── training/
│   ├── trainer.py            # DendriticTrainer
│   ├── losses.py             # DendriticLoss, diversity/sparsity losses
│   └── metrics.py            # Branch utilization, gradient tracking
└── utils/
    ├── config.py             # Configuration management
    └── device.py             # MPS/CUDA/CPU utilities
```

---

## 7. Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_branches` | 4 | Branches per neuron |
| `spike_sharpness` | 10.0 | Sigmoid steepness |
| `branch_threshold` | 0.5 | Branch activation threshold |
| `soma_threshold` | 1.0 | Soma activation threshold |
| `grow_threshold` | 0.8 | Utilization to trigger growth |
| `prune_threshold` | 0.05 | Utilization to trigger pruning |
| `ema_decay` | 0.99 | EMA for utilization tracking |

---

## 8. Experiments & Results

### XOR Proof-of-Concept

| Model | Accuracy |
|-------|----------|
| Standard Perceptron | 50% (cannot solve) |
| **Dendritic Neuron (2 branches)** | **100%** |

This proves a single dendritic neuron is more powerful than a perceptron.

### MNIST Classification

Dendritic classifiers achieve comparable accuracy to standard MLPs while providing:
- Interpretable branch activations
- Sparse connectivity (lower compute)
- Dynamic architecture adaptation

---

## 9. Future Directions

1. **Sparse Operations**: Optimize einsum for sparse masks
2. **Quantization**: INT8/INT4 inference
3. **KV Caching**: Efficient LLM inference
4. **Larger Scale**: Train on real language datasets
5. **Multi-Modal**: Vision-language dendritic models
