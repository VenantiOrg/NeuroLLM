"""
Benchmark NeuroLLM: Comprehensive performance testing.

Tests:
1. Memory usage
2. Inference speed
3. Training speed
4. Self-learning effectiveness
5. Brain mechanism overhead
"""

import torch
import time
import gc
import sys
from typing import Dict, List
import traceback

# Add parent to path
sys.path.insert(0, '/Users/gursimranbhullar/Documents/Apps/NeuroLLM')


def get_memory_usage() -> float:
    """Get current memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    elif torch.backends.mps.is_available():
        # MPS doesn't have direct memory tracking
        return 0
    return 0


def format_time(seconds: float) -> str:
    """Format time nicely."""
    if seconds < 0.001:
        return f"{seconds * 1000000:.1f} µs"
    elif seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"


def benchmark_model_sizes():
    """Benchmark different model sizes."""
    print("\n" + "=" * 60)
    print("MODEL SIZE COMPARISON")
    print("=" * 60)
    
    from neurallm.models import NeuroLLM
    
    sizes = ["tiny", "small"]  # Skip large for speed
    results = []
    
    for size in sizes:
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        try:
            model = NeuroLLM.create(vocab_size=1000, size=size)
            params = sum(p.numel() for p in model.parameters())
            
            # Forward pass timing
            tokens = torch.randint(0, 1000, (1, 32))
            
            # Warmup
            with torch.no_grad():
                _ = model(tokens)
            
            # Time forward
            start = time.perf_counter()
            with torch.no_grad():
                for _ in range(10):
                    _ = model(tokens)
            forward_time = (time.perf_counter() - start) / 10
            
            results.append({
                'size': size,
                'params': params,
                'forward_ms': forward_time * 1000,
            })
            
            print(f"\n{size.upper()}:")
            print(f"  Parameters: {params:,}")
            print(f"  Forward: {format_time(forward_time)}")
            
            del model
            
        except Exception as e:
            print(f"  Error: {e}")
    
    return results


def benchmark_brain_mechanisms():
    """Benchmark individual brain mechanisms."""
    print("\n" + "=" * 60)
    print("BRAIN MECHANISM BENCHMARKS")
    print("=" * 60)
    
    # Neuromodulation
    print("\n1. NEUROMODULATION")
    from neurallm.brain import NeuromodulationSystem
    neuromod = NeuromodulationSystem(dim=256)
    
    start = time.perf_counter()
    for _ in range(1000):
        neuromod.update(loss=1.5, reward=0.5)
    neuromod_time = (time.perf_counter() - start) / 1000
    print(f"   Update time: {format_time(neuromod_time)}")
    
    # Episodic Memory
    print("\n2. EPISODIC MEMORY")
    from neurallm.brain import EpisodicMemory
    episodic = EpisodicMemory(dim=256, max_episodes=100)
    
    # Store
    start = time.perf_counter()
    for _ in range(100):
        episodic.store(torch.randn(256), torch.randn(256), reward=1.0)
    store_time = (time.perf_counter() - start) / 100
    print(f"   Store time: {format_time(store_time)}")
    
    # Retrieve
    start = time.perf_counter()
    for _ in range(100):
        _ = episodic.retrieve(torch.randn(256), top_k=5)
    retrieve_time = (time.perf_counter() - start) / 100
    print(f"   Retrieve time: {format_time(retrieve_time)}")
    
    # Working Memory
    print("\n3. WORKING MEMORY")
    from neurallm.brain import WorkingMemory
    working = WorkingMemory(dim=256, num_slots=32)
    
    start = time.perf_counter()
    for _ in range(100):
        query = torch.randn(4, 256)
        _ = working.read(query)
        working.write(query, query)
    wm_time = (time.perf_counter() - start) / 100
    print(f"   Read/Write time: {format_time(wm_time)}")
    
    # Predictive Coding
    print("\n4. PREDICTIVE CODING")
    from neurallm.layers import PredictiveCodingLayer
    pred = PredictiveCodingLayer(dim=256)
    
    x = torch.randn(4, 32, 256)
    start = time.perf_counter()
    for _ in range(100):
        _ = pred(x)
    pred_time = (time.perf_counter() - start) / 100
    print(f"   Forward time: {format_time(pred_time)}")
    
    # Symbolic Reasoning
    print("\n5. SYMBOLIC REASONING")
    from neurallm.layers import SymbolicReasoningLayer
    symbolic = SymbolicReasoningLayer(dim=256, num_rules=32)
    
    x = torch.randn(4, 256)
    start = time.perf_counter()
    for _ in range(50):
        _ = symbolic(x)
    sym_time = (time.perf_counter() - start) / 50
    print(f"   Forward time: {format_time(sym_time)}")
    
    # Causal Inference
    print("\n6. CAUSAL INFERENCE")
    from neurallm.layers import CausalInferenceLayer
    causal = CausalInferenceLayer(dim=256, num_variables=16)
    
    x = torch.randn(4, 32, 256)
    start = time.perf_counter()
    for _ in range(50):
        _ = causal(x)
    causal_time = (time.perf_counter() - start) / 50
    print(f"   Forward time: {format_time(causal_time)}")


def benchmark_self_learning():
    """Benchmark self-learning capabilities."""
    print("\n" + "=" * 60)
    print("SELF-LEARNING BENCHMARKS")
    print("=" * 60)
    
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=1000, size="tiny")
    tokens = torch.randint(0, 1000, (1, 32))
    
    # Hebbian update
    print("\n1. HEBBIAN UPDATE")
    _ = model(tokens)  # Forward to populate activations
    
    start = time.perf_counter()
    for _ in range(100):
        model.hebbian_update()
    hebbian_time = (time.perf_counter() - start) / 100
    print(f"   Time: {format_time(hebbian_time)}")
    
    # Correction update
    print("\n2. CORRECTION UPDATE")
    prompt = torch.randint(0, 1000, (1, 16))
    correct = torch.randint(0, 1000, (1, 16))
    
    start = time.perf_counter()
    for _ in range(5):
        _ = model.correction_update(prompt, correct)
    correction_time = (time.perf_counter() - start) / 5
    print(f"   Time: {format_time(correction_time)}")
    
    # Store successful response
    print("\n3. STORE SUCCESSFUL RESPONSE")
    start = time.perf_counter()
    for _ in range(100):
        model.store_successful_response(prompt, correct, reward=1.0)
    store_time = (time.perf_counter() - start) / 100
    print(f"   Time: {format_time(store_time)}")
    
    # Get stats
    stats = model.get_stats()
    print(f"\n4. STATS")
    print(f"   Hebbian updates: {stats['hebbian_updates']}")
    print(f"   Corrections: {stats['corrections']}")
    print(f"   Episodic memories: {stats['episodic_memory']['num_stored']}")


def benchmark_inference_speed():
    """Benchmark inference speed."""
    print("\n" + "=" * 60)
    print("INFERENCE SPEED")
    print("=" * 60)
    
    from neurallm.models import NeuroLLM
    
    model = NeuroLLM.create(vocab_size=1000, size="tiny")
    model.eval()
    
    # Different sequence lengths
    seq_lengths = [16, 32, 64, 128]
    
    print("\nForward pass (batch=1):")
    for seq_len in seq_lengths:
        tokens = torch.randint(0, 1000, (1, seq_len))
        
        # Warmup
        with torch.no_grad():
            _ = model(tokens)
        
        # Time
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(20):
                _ = model(tokens)
        avg_time = (time.perf_counter() - start) / 20
        
        tokens_per_sec = seq_len / avg_time
        print(f"   seq_len={seq_len}: {format_time(avg_time)} ({tokens_per_sec:.0f} tok/s)")
    
    # Generation
    print("\nGeneration:")
    prompt = torch.randint(0, 1000, (1, 8))
    
    start = time.perf_counter()
    with torch.no_grad():
        output = model.generate(prompt, max_new_tokens=32, do_hebbian=False)
    gen_time = time.perf_counter() - start
    
    new_tokens = output.shape[1] - 8
    print(f"   32 new tokens: {format_time(gen_time)} ({new_tokens/gen_time:.1f} tok/s)")


def benchmark_comparison():
    """Compare with standard transformer."""
    print("\n" + "=" * 60)
    print("NEURO vs STANDARD TRANSFORMER")
    print("=" * 60)
    
    from neurallm.models import NeuroLLM
    
    # NeuroLLM
    neuro = NeuroLLM.create(vocab_size=1000, size="tiny")
    neuro_params = sum(p.numel() for p in neuro.parameters())
    
    # Simple transformer for comparison
    class SimpleTransformer(torch.nn.Module):
        def __init__(self, vocab_size, dim=128, num_layers=4, num_heads=4):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab_size, dim)
            self.layers = torch.nn.ModuleList([
                torch.nn.TransformerEncoderLayer(dim, num_heads, dim*4, batch_first=True)
                for _ in range(num_layers)
            ])
            self.output = torch.nn.Linear(dim, vocab_size)
        
        def forward(self, x):
            h = self.embed(x)
            for layer in self.layers:
                h = layer(h)
            return self.output(h)
    
    simple = SimpleTransformer(1000, dim=128, num_layers=4, num_heads=4)
    simple_params = sum(p.numel() for p in simple.parameters())
    
    tokens = torch.randint(0, 1000, (1, 32))
    
    # Warmup
    with torch.no_grad():
        _ = neuro(tokens)
        _ = simple(tokens)
    
    # NeuroLLM time
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            _ = neuro(tokens)
    neuro_time = (time.perf_counter() - start) / 20
    
    # Simple time
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            _ = simple(tokens)
    simple_time = (time.perf_counter() - start) / 20
    
    print(f"\nNeuroLLM:")
    print(f"   Parameters: {neuro_params:,}")
    print(f"   Forward: {format_time(neuro_time)}")
    print(f"   Features: Memory, Reasoning, Self-learning")
    
    print(f"\nSimple Transformer:")
    print(f"   Parameters: {simple_params:,}")
    print(f"   Forward: {format_time(simple_time)}")
    print(f"   Features: None")
    
    overhead = (neuro_time / simple_time - 1) * 100
    print(f"\nOverhead for brain features: {overhead:.1f}%")


def main():
    print("=" * 60)
    print("   NEURALLM COMPREHENSIVE BENCHMARK")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"PyTorch: {torch.__version__}")
    
    try:
        benchmark_model_sizes()
    except Exception as e:
        print(f"Error in model sizes: {e}")
        traceback.print_exc()
    
    try:
        benchmark_brain_mechanisms()
    except Exception as e:
        print(f"Error in brain mechanisms: {e}")
        traceback.print_exc()
    
    try:
        benchmark_inference_speed()
    except Exception as e:
        print(f"Error in inference speed: {e}")
        traceback.print_exc()
    
    try:
        benchmark_self_learning()
    except Exception as e:
        print(f"Error in self-learning: {e}")
        traceback.print_exc()
    
    try:
        benchmark_comparison()
    except Exception as e:
        print(f"Error in comparison: {e}")
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("   BENCHMARK COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
