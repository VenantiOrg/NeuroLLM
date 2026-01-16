import torch

from neurallm.models.dendritic_llm import DendriticLLM
from neurallm.models.reasoning_llm import ReasoningLLM


def test_dendritic_llm_rope_breaks_symmetry():
    torch.manual_seed(0)
    model = DendriticLLM(
        vocab_size=64,
        dim=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=16,
        dynamic=False,
    )
    model.eval()

    tokens_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    tokens_b = torch.tensor([[4, 3, 2, 1]], dtype=torch.long)
    logits_a = model(tokens_a)
    logits_b = model(tokens_b)

    # With RoPE, different token order should change outputs.
    assert not torch.allclose(logits_a, logits_b)


def test_reasoning_llm_rope_breaks_symmetry():
    torch.manual_seed(0)
    model = ReasoningLLM(
        vocab_size=64,
        dim=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=16,
        memory_slots=8,
    )
    model.eval()

    tokens_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    tokens_b = torch.tensor([[4, 3, 2, 1]], dtype=torch.long)
    logits_a = model(tokens_a)
    logits_b = model(tokens_b)

    assert not torch.allclose(logits_a, logits_b)
