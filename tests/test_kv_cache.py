import torch

from neurallm.models.dendritic_llm import DendriticLLM


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = DendriticLLM(
        vocab_size=64,
        dim=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=16,
        memory_slots=0,
        episodic_size=0,
        use_predictive=False,
        use_symbolic=False,
        use_causal=False,
        dynamic=False,
        dropout=0.0,
    )
    model.eval()

    tokens = torch.randint(0, 64, (1, 8))
    full_logits = model(tokens)

    kv_cache = [{"k": None, "v": None} for _ in model.layers]
    step_logits = []
    for idx in range(tokens.shape[1]):
        token = tokens[:, idx:idx + 1]
        logits = model.forward_with_cache(token, start_pos=idx, kv_cache=kv_cache)
        step_logits.append(logits)

    cached_logits = torch.cat(step_logits, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-5)
