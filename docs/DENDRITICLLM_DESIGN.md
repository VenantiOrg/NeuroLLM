# DendriticLLM Design Guarantees

This document captures the behavioral guarantees for the canonical
`DendriticLLM` architecture. The goal is to keep brain-inspired
mechanisms while preserving training stability and inference efficiency.

## Scope

This applies to `neurallm/models/dendritic_llm.py` and its core
components used by training/inference.

## Guarantees

### Positional Encoding
- Every attention layer MUST receive explicit positional encoding.
- RoPE is the default and must be applied to Q/K before attention.
- If RoPE is disabled, a learned positional embedding MUST be used.
- Tests must verify order sensitivity (token permutation changes logits).

### Dendritic Attention Semantics
- Each attention head MUST use a learnable threshold.
- Spike sharpness MUST affect the gating curve.
- Sparsification must be differentiable during training.
- A standard attention fallback must exist for debugging.

### Dendritic MLP Routing
- Branch growth/pruning MUST be safe for optimizers.
- Use preallocated parameters with an active mask (no module rewire).
- Inactive branches MUST be skipped in forward.
- Utilization metrics MUST be stable per epoch.

### Memory + Predictive Modules
- State MUST be reset per batch to avoid cross-batch leakage.
- Working/episodic memory buffers MUST be detached from gradients.
- Predictive state MUST be explicit and resettable.
- Training can keep modules on, but state must be deterministic.

### Reasoning Gates
- Symbolic and causal modules MUST be gated by learnable signals.
- When gates are low, inference SHOULD skip heavy compute.
- Outputs MUST reflect gating weights (no dead gates).

### Inference Efficiency
- KV caching must be supported for autoregressive decoding.
- SDPA/FlashAttention path should be used when available.
- Quantization hooks should allow INT8/INT4 weights without code changes.

## Non-Goals
- This document does not define dataset or optimizer choices.
- This document does not require biological MLP variants to be used
  in the canonical path.
