import torch

from neurallm.models.dendritic_llm import DendriticLLM


def test_reset_state_clears_memory_and_predictive():
    torch.manual_seed(0)
    model = DendriticLLM(
        vocab_size=64,
        dim=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=16,
        memory_slots=4,
        use_predictive=True,
        use_symbolic=False,
        use_causal=False,
        dynamic=False,
    )
    model.train()

    tokens = torch.randint(0, 64, (2, 6))
    _ = model(tokens)

    assert model.working_memory is not None
    assert model.working_memory.memory.abs().sum().item() > 0

    predictive_layers = [layer for layer in model.layers if layer.use_predictive]
    assert predictive_layers
    assert predictive_layers[0].predictive.prev_hidden is not None

    model.reset_state()

    assert model.working_memory.memory.abs().sum().item() == 0
    assert predictive_layers[0].predictive.prev_hidden is None
