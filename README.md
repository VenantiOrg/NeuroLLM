<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-red?style=for-the-badge&logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey?style=for-the-badge" alt="License">
  <img src="https://img.shields.io/badge/Apple%20Silicon-MPS%20Optimized-black?style=for-the-badge&logo=apple" alt="MPS">
</p>

<h1 align="center">🧠 NeuroLLM</h1>

<p align="center">
  <strong>A Biologically-Inspired Neural Architecture with Dendritic Mixture-of-Experts</strong>
</p>

<p align="center">
  <em>Where each neuron operates as a miniature mixture-of-experts system, mimicking the computational richness of biological dendritic trees.</em>
</p>

---

## 🌟 Overview

**NeuroLLM** is a novel neural network architecture developed by [Venanti](https://venanti.org) that fundamentally reimagines how artificial neurons process information. Unlike traditional fully-connected layers where neurons compute a single weighted sum, NeuroLLM neurons feature **dendritic branches** — parallel computational pathways that independently process input subsets before aggregating at the soma.

This design is inspired by neuroscience research showing that biological dendrites perform sophisticated local computations, effectively making each neuron a multi-expert system.

### Why Dendritic Computation?

| Traditional Neuron | NeuroLLM Dendritic Neuron |
|-------------------|---------------------------|
| Single weighted sum | Multiple parallel branches |
| All inputs treated equally | Input partitioning by branch |
| Fixed computation pattern | Dynamic, learnable routing |
| Limited local processing | Rich local expert specialization |

---

## 🏗️ Architecture

```
                    ┌─────────────────────────────────────┐
                    │         Dendritic Neuron            │
                    ├─────────────────────────────────────┤
    Input           │  Branch₁ ─┬─▶ Activation₁ ─┐       │
      ↓             │  Branch₂ ─┼─▶ Activation₂ ─┼─▶ Σ ──┼──▶ Output
  Partition         │  Branch₃ ─┼─▶ Activation₃ ─┤       │
      ↓             │  Branch₄ ─┴─▶ Activation₄ ─┘       │
  [S₁,S₂,S₃,S₄]     │                                     │
                    │  Each branch = local expert         │
                    │  Soma = gating & aggregation        │
                    └─────────────────────────────────────┘
```

### Core Components

| Component | Description |
|-----------|-------------|
| **DendriticLayer** | Drop-in replacement for `nn.Linear` with branch-based computation |
| **DynamicDendriticMLP** | Auto-evolving MLP that grows/prunes branches based on utilization |
| **DendriticAttention** | Attention mechanism with per-head learnable thresholds |
| **DendriticLLM** | Full language model with self-learning architecture evolution |

---

## ✨ Key Features

### 🌿 Biologically-Inspired Design
- **Dendritic Branches**: Multiple parallel processing pathways per neuron
- **Learnable Thresholds**: Differentiable spike/activation thresholds
- **Sparse Connectivity**: Enforced input partitioning like biological dendrites

### 🔄 Self-Learning Architecture
- **Dynamic Growth**: Branches automatically spawn when utilization exceeds 80%
- **Automatic Pruning**: Under-utilized branches (<5%) are pruned during training
- **Adaptive Capacity**: Model complexity evolves to match task requirements

### ⚡ Performance Optimized
- **Apple Silicon (MPS)**: Native optimization for M1/M2/M3 chips
- **CUDA Support**: Full GPU acceleration on NVIDIA hardware
- **Memory Efficient**: Sparse operations reduce memory footprint

### 🧪 Research-Ready
- **Ablation Studies**: Built-in tools for architecture analysis
- **Curriculum Training**: Multi-stage training with progressive complexity
- **Comprehensive Benchmarks**: Arithmetic, reasoning, and language tasks

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/VenantiOrg/NeuroLLM.git
cd NeuroLLM
pip install -e .
```

### Basic Usage

```python
from neurallm.core import DendriticLayer
from neurallm.models import DendriticLLM

# Single dendritic layer (drop-in replacement for nn.Linear)
layer = DendriticLayer(
    in_features=784,
    out_features=256,
    num_branches=8,
    mask_type="contiguous"
)

# Self-learning language model
llm = DendriticLLM(
    vocab_size=32000,
    dim=512,
    num_layers=6,
    num_branches=4,
    max_branches=16,
    dynamic=True,  # Enable architecture evolution
)
```

### Training

```bash
# Curriculum-based training with progressive stages
python experiments/train_curriculum.py

# English language training with reasoning
python experiments/train_english.py

# Algorithmic reasoning training
python experiments/train_algorithmic.py
```

---

## 📊 Benchmarks

### Arithmetic Reasoning

| Model Size | Addition | Subtraction | Multiplication |
|------------|----------|-------------|----------------|
| 30M params | 94.2%    | 91.8%       | 87.4%          |
| 60M params | 97.1%    | 95.3%       | 92.6%          |

### Architecture Efficiency

| Metric | Standard MLP | NeuroLLM |
|--------|--------------|----------|
| Parameters | 100% | 78% (sparse) |
| Training FLOPs | 100% | 85% |
| Branch Utilization | N/A | 72% avg |

---

## 📁 Project Structure

```
NeuroLLM/
├── neurallm/
│   ├── core/           # Core dendritic layers & primitives
│   ├── layers/         # Advanced layer implementations
│   ├── models/         # Complete model architectures
│   ├── brain/          # Biological computation modules
│   ├── training/       # Training utilities & schedulers
│   └── utils/          # Helpers & device management
├── experiments/        # Training scripts & benchmarks
├── tests/              # Comprehensive test suite
├── docs/               # Documentation
└── configs/            # Model configurations
```

---

## 📖 Documentation

| Document | Description |
|----------|-------------|
| [System Documentation](docs/SYSTEM_DOCUMENTATION.md) | Complete architecture explanation |
| [API Reference](docs/API_REFERENCE.md) | Class and function reference |

---

## 🔬 Research

This architecture builds upon research in:

- **Dendritic Computation**: How biological dendrites perform local nonlinear processing
- **Mixture of Experts**: Sparse expert routing for efficient computation
- **Neural Architecture Search**: Dynamic, training-time architecture evolution
- **Sparse Networks**: Lottery Ticket Hypothesis and structured sparsity

---

## 🛡️ License

This project is licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**.

**You may:**
- ✅ Use for research and personal projects
- ✅ Share with attribution

**You may not:**
- ❌ Use for commercial purposes
- ❌ Distribute modified versions
- ❌ Sublicense

For commercial licensing, contact: [support@venanti.org](mailto:support@venanti.org)

---

## 🏢 About Venanti

NeuroLLM is developed by **[Venanti](https://venanti.org)**, an AI research company pioneering intelligent technology solutions. Our products include [Vorilio](https://vorilio.com), an AI-powered video translation platform.

---

<p align="center">
  <strong>Built with 🧠 by Venanti</strong>
</p>
