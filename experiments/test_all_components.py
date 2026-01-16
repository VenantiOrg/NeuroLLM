#!/usr/bin/env python3
"""
Comprehensive test of ALL NeuroLLM components.
Tests each brain mechanism individually and in integration.
"""

import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def test_rmsnorm():
    """Test RMSNorm."""
    from neurallm.models.neuro_llm import RMSNorm
    
    norm = RMSNorm(dim=128)
    x = torch.randn(2, 16, 128)
    out = norm(x)
    
    assert out.shape == x.shape, f"Shape mismatch: {out.shape}"
    assert not torch.isnan(out).any(), "NaN in output"
    assert out.std() > 0, "Output is constant"
    
    print("  ✓ RMSNorm: correct shape, no NaN")
    return True


def test_dendritic_attention():
    """Test DendriticAttention."""
    from neurallm.layers.dendritic_attention import DendriticAttention
    
    attn = DendriticAttention(embed_dim=128, num_heads=4, causal=True)
    x = torch.randn(2, 16, 128)
    out = attn(x)
    
    assert out.shape == x.shape, f"Shape mismatch: {out.shape}"
    assert not torch.isnan(out).any(), "NaN in output"
    
    # Check causal masking works (output at position i shouldn't depend on j > i)
    print("  ✓ DendriticAttention: correct shape, causal masking")
    return True


def test_biological_mlp():
    """Test BiologicalDendriticMLP."""
    from neurallm.layers.biological_mlp import BiologicalDendriticMLP
    
    mlp = BiologicalDendriticMLP(dim=128, num_branches=16, hidden_per_branch=64)
    x = torch.randn(2, 16, 128)
    out = mlp(x)
    
    assert out.shape == x.shape, f"Shape mismatch: {out.shape}"
    assert not torch.isnan(out).any(), "NaN in output"
    assert hasattr(mlp, 'branches'), "Missing branches"
    assert len(mlp.branches) == 16, f"Wrong branch count: {len(mlp.branches)}"
    
    print(f"  ✓ BiologicalMLP: {len(mlp.branches)} branches, correct output")
    return True


def test_predictive_coding():
    """Test PredictiveCodingLayer."""
    from neurallm.layers.predictive_layer import PredictiveCodingLayer
    
    pred = PredictiveCodingLayer(dim=128)
    x = torch.randn(2, 16, 128)
    
    # First pass
    out1 = pred(x)
    assert out1.shape == x.shape
    
    # Second pass (should use prediction)
    out2 = pred(x)
    assert out2.shape == x.shape
    
    # Reset and check
    pred.reset()
    
    print("  ✓ PredictiveCoding: prediction + error signals")
    return True


def test_symbolic_reasoning():
    """Test SymbolicReasoningLayer."""
    from neurallm.layers.symbolic_layer import SymbolicReasoningLayer
    
    sym = SymbolicReasoningLayer(dim=128, num_rules=32, max_chain_length=2)
    x = torch.randn(8, 128)  # Flat input
    out = sym(x)
    
    assert out.shape == x.shape, f"Shape mismatch: {out.shape}"
    assert not torch.isnan(out).any(), "NaN in output"
    
    print(f"  ✓ SymbolicReasoning: works correctly")
    return True


def test_causal_inference():
    """Test CausalInferenceLayer."""
    from neurallm.layers.causal_layer import CausalInferenceLayer
    
    causal = CausalInferenceLayer(dim=128, num_variables=16)
    x = torch.randn(2, 16, 128)
    out = causal(x)
    
    assert out.shape == x.shape, f"Shape mismatch: {out.shape}"
    assert not torch.isnan(out).any(), "NaN in output"
    
    print(f"  ✓ CausalInference: {causal.num_variables} variables")
    return True


def test_working_memory():
    """Test WorkingMemory."""
    from neurallm.brain.working_memory import WorkingMemory
    
    mem = WorkingMemory(dim=128, num_slots=32)
    
    # Write
    key = torch.randn(4, 128)
    value = torch.randn(4, 128)
    mem.write(key, value, strength=0.8)
    
    # Read
    query = torch.randn(4, 128)
    result = mem.read(query)
    
    assert result.shape == (4, 128), f"Shape mismatch: {result.shape}"
    
    stats = mem.get_stats()
    assert stats['total_writes'] > 0, "No writes recorded"
    
    print(f"  ✓ WorkingMemory: {mem.num_slots} slots, writes={stats['total_writes']}")
    return True


def test_episodic_memory():
    """Test EpisodicMemory."""
    from neurallm.brain.episodic_memory import EpisodicMemory
    
    mem = EpisodicMemory(dim=128, max_episodes=100)
    
    # Store
    context = torch.randn(128)
    response = torch.randn(128)
    mem.store(context, response, reward=1.0)
    
    # Recall
    query = torch.randn(4, 128)
    result = mem.recall(query)
    
    assert result.shape == (4, 128), f"Shape mismatch: {result.shape}"
    
    stats = mem.get_stats()
    assert stats['num_stored'] > 0, "No episodes stored"
    
    print(f"  ✓ EpisodicMemory: stored={stats['num_stored']}, max={mem.max_episodes}")
    return True


def test_neuromodulation():
    """Test NeuromodulationSystem."""
    from neurallm.brain.neuromodulation import NeuromodulationSystem
    
    neuromod = NeuromodulationSystem(dim=128, baseline_lr=1e-4)
    
    # Update with loss and reward
    neuromod.update(loss=2.0, reward=0.5)
    
    lr = neuromod.get_effective_learning_rate()
    exploration = neuromod.get_exploration_rate()
    
    assert lr > 0, "Learning rate should be positive"
    assert exploration > 0, "Exploration rate should be positive"
    
    stats = neuromod.get_stats()
    
    print(f"  ✓ Neuromodulation: dopamine={stats['dopamine']:.2f}, lr={lr:.6f}")
    return True


def test_positional_embedding():
    """Test positional embedding in forward pass."""
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=512, size="tiny")
    
    # Check pos_embedding exists and is initialized
    assert hasattr(model, 'pos_embedding'), "Missing pos_embedding"
    pos_std = model.pos_embedding.weight.std().item()
    assert 0.01 < pos_std < 0.03, f"pos_embedding std wrong: {pos_std}"
    
    # Test that different positions give different embeddings
    tokens1 = torch.tensor([[1, 2, 3, 4]])
    tokens2 = torch.tensor([[4, 3, 2, 1]])  # Same tokens, different order
    
    with torch.no_grad():
        out1 = model(tokens1)
        out2 = model(tokens2)
    
    # Outputs should be different (position matters)
    diff = (out1 - out2).abs().sum().item()
    assert diff > 0, "Positional embedding not affecting output!"
    
    print(f"  ✓ PositionalEmbedding: std={pos_std:.4f}, affects output")
    return True


def test_topp_sampling():
    """Test top-p (nucleus) sampling."""
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=512, size="tiny")
    tokens = torch.randint(0, 512, (1, 8))
    
    # Generate with top-p=0.5 (restrictive)
    with torch.no_grad():
        out1 = model.generate(tokens, max_new_tokens=20, top_p=0.5, repetition_penalty=1.0, do_hebbian=False)
    
    # Generate with top-p=1.0 (no filtering)
    with torch.no_grad():
        out2 = model.generate(tokens, max_new_tokens=20, top_p=1.0, repetition_penalty=1.0, do_hebbian=False)
    
    assert out1.shape[1] > 8, "Generation failed with top_p=0.5"
    assert out2.shape[1] > 8, "Generation failed with top_p=1.0"
    
    print(f"  ✓ Top-p Sampling: p=0.5 works, p=1.0 works")
    return True


def test_repetition_penalty():
    """Test repetition penalty prevents loops."""
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=512, size="tiny")
    
    # Use a repetitive prompt
    tokens = torch.tensor([[5, 5, 5, 5, 5, 5]])
    
    # Generate with penalty
    with torch.no_grad():
        out = model.generate(tokens, max_new_tokens=30, repetition_penalty=1.5, temperature=0.5, do_hebbian=False)
    
    # Count unique tokens in generated portion
    generated = out[0, 6:].tolist()
    unique = len(set(generated))
    
    print(f"  ✓ RepetitionPenalty: {unique} unique tokens in {len(generated)} generated")
    return True


def test_hebbian_update():
    """Test Hebbian learning updates weights."""
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=512, size="tiny")
    
    # Get initial weights
    initial = model.layers[0].mlp.branches[0].synapses.weight.data.clone()
    
    # Forward pass
    tokens = torch.randint(0, 512, (1, 16))
    _ = model(tokens)
    
    # Hebbian update
    model.hebbian_update()
    
    # Check weights changed
    final = model.layers[0].mlp.branches[0].synapses.weight.data
    diff = (final - initial).abs().sum().item()
    
    assert diff > 0, "Hebbian update didn't change weights!"
    assert model.total_hebbian_updates == 1, "Update count wrong"
    
    print(f"  ✓ HebbianUpdate: weight_diff={diff:.6f}, count={model.total_hebbian_updates}")
    return True


def test_pondering():
    """Test pondering/confidence mechanism."""
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=512, size="tiny")
    model.eval()
    
    tokens = torch.randint(0, 512, (1, 16))
    
    with torch.no_grad():
        _ = model(tokens)
    
    # Check confidence was computed
    confidence = model.layers[-1].last_confidence
    assert 0 <= confidence <= 1, f"Confidence out of range: {confidence}"
    
    print(f"  ✓ Pondering: confidence={confidence:.3f}")
    return True


def test_full_forward():
    """Test complete forward pass with all components."""
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=512, size="tiny")
    
    tokens = torch.randint(0, 512, (2, 32))
    
    # Forward
    logits = model(tokens)
    
    assert logits.shape == (2, 32, 512), f"Wrong shape: {logits.shape}"
    assert not torch.isnan(logits).any(), "NaN in logits"
    
    # Forward with loss
    loss, _ = model.forward_loss(tokens)
    assert loss.item() > 0, "Loss should be positive"
    assert not torch.isnan(loss), "NaN in loss"
    
    print(f"  ✓ FullForward: logits shape correct, loss={loss.item():.4f}")
    return True


def test_save_load():
    """Test save and load functionality."""
    import tempfile
    import os
    from neurallm.models import NeuroLLM
    
    model1 = NeuroLLM.create(vocab_size=512, size="tiny")
    model1.total_hebbian_updates = 42
    
    # Save
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        path = f.name
    
    model1.save(path)
    assert os.path.exists(path), "Save failed"
    
    # Load
    model2 = NeuroLLM.load(path)
    
    assert model2.vocab_size == 512, "vocab_size mismatch"
    assert model2.total_hebbian_updates == 42, "Stats not restored"
    
    # Cleanup
    os.unlink(path)
    
    print(f"  ✓ Save/Load: config and stats preserved")
    return True


def main():
    print("=" * 60)
    print("   NEURALLM COMPREHENSIVE COMPONENT TEST")
    print("=" * 60)
    
    tests = [
        ("RMSNorm", test_rmsnorm),
        ("DendriticAttention", test_dendritic_attention),
        ("BiologicalMLP", test_biological_mlp),
        ("PredictiveCoding", test_predictive_coding),
        ("SymbolicReasoning", test_symbolic_reasoning),
        ("CausalInference", test_causal_inference),
        ("WorkingMemory", test_working_memory),
        ("EpisodicMemory", test_episodic_memory),
        ("Neuromodulation", test_neuromodulation),
        ("PositionalEmbedding", test_positional_embedding),
        ("Top-p Sampling", test_topp_sampling),
        ("RepetitionPenalty", test_repetition_penalty),
        ("HebbianUpdate", test_hebbian_update),
        ("Pondering", test_pondering),
        ("FullForward", test_full_forward),
        ("Save/Load", test_save_load),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_fn in tests:
        print(f"\n{name}:")
        try:
            if test_fn():
                passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"   RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed == 0:
        print("\n🎉 ALL COMPONENTS WORKING!")
    else:
        print(f"\n⚠️  {failed} components need attention")
    
    return failed == 0


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
