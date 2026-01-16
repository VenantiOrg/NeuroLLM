# ============================================================
# Kaggle TPU v5e-8 Training Notebook
# ============================================================
# 
# 1. Set Accelerator to "TPU v3-8" in Settings
# 2. Run this cell to install dependencies and train
# ============================================================

# Step 1: Install dependencies
!pip install -q tiktoken torch_xla

# Step 2: Clone/upload your NeuroLLM code
# If using Kaggle Dataset:
# !cp -r /kaggle/input/neurallm/* .

# Step 3: Setup TPU
import torch
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    print(f"TPU available! Cores: {xm.xrt_world_size()}")
except ImportError:
    print("torch_xla not available, using GPU/CPU")

# Step 4: Run training
# Option A: Full curriculum
!python experiments/train_curriculum_tpu.py \
    --steps_per_stage 500 \
    --batch_size 128 \
    --lr 1e-3 \
    --target_acc 70 \
    --eval_every 100 \
    --output neuro_curriculum_tpu.pt

# Option B: From checkpoint (if you have a pretrained model)
# !python experiments/train_curriculum_tpu.py \
#     --checkpoint neuro_bpe_pretrained.pt \
#     --steps_per_stage 500 \
#     --batch_size 128 \
#     --output neuro_curriculum_tpu.pt

# ============================================================
# TPU Training Tips:
# ============================================================
# 1. Batch size: 128 per core × 8 cores = 1024 effective batch
# 2. Learning rate: Scale up with batch size (1e-3 instead of 3e-4)
# 3. Steps: Fewer steps needed due to larger batches
# 4. Memory: TPU v5e-8 has 128GB RAM - can use larger models
# 5. Speed: Expect 5-10x speedup vs single GPU
# ============================================================
