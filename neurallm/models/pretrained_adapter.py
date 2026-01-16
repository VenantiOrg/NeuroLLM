from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, Any

from neurallm.layers.stable_dendritic_mlp import StableDendriticMLP
from neurallm.layers.biological_mlp import BiologicalDendriticMLP
from neurallm.models.dendritic_llm import DendriticLLM, RMSNorm


class DendriticAdapterBlock(nn.Module):
    """Lightweight dendritic adapter block (MLP-only)."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 2.0,
        mlp_type: str = "stable",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = max(1, int(dim * mlp_ratio))
        self.norm = RMSNorm(dim)
        if mlp_type == "biological":
            self.mlp = BiologicalDendriticMLP(dim, hidden_dim=hidden_dim)
        elif mlp_type == "standard":
            self.mlp = nn.Sequential(
                nn.Linear(dim, hidden_dim, bias=False),
                nn.SiLU(),
                nn.Linear(hidden_dim, dim, bias=False),
            )
        else:
            self.mlp = StableDendriticMLP(dim, hidden_dim=hidden_dim, dynamic=False, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.dropout(self.mlp(self.norm(x)))


class PretrainedAdapterLM(nn.Module):
    """
    Wrap a pretrained causal LM and add dendritic adapter blocks.

    This preserves pretrained fluency while allowing dendritic modules
    to specialize for reasoning tasks.
    """

    def __init__(
        self,
        base_model_name: str,
        adapter_layers: int = 2,
        adapter_scale: float = 0.5,
        adapter_mlp_ratio: float = 2.0,
        adapter_mlp_type: str = "stable",
        adapter_dropout: float = 0.0,
        freeze_base: bool = True,
        local_files_only: bool = False,
        head_config: Optional[Dict[str, Any]] = None,
        apply_heads_during_training: bool = False,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModelForCausalLM
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("transformers is required for PretrainedAdapterLM.") from exc

        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            local_files_only=local_files_only,
        )
        self.base_model.config.use_cache = True
        if freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad = False

        dim = getattr(self.base_model.config, "hidden_size", None)
        if dim is None:
            raise ValueError("Base model config missing hidden_size.")

        self.adapter_blocks = nn.ModuleList([
            DendriticAdapterBlock(
                dim=dim,
                mlp_ratio=adapter_mlp_ratio,
                mlp_type=adapter_mlp_type,
                dropout=adapter_dropout,
            )
            for _ in range(adapter_layers)
        ])
        self.adapter_scale = adapter_scale
        self.apply_heads_during_training = apply_heads_during_training

        self.heads = None
        if head_config:
            max_len = getattr(self.base_model.config, "max_position_embeddings", 2048)
            head_model = DendriticLLM(
                vocab_size=self.base_model.config.vocab_size,
                dim=1,
                num_layers=0,
                num_heads=1,
                max_seq_len=max_len,
                num_branches=1,
                max_branches=1,
                dropout=0.0,
                dynamic=False,
                tie_weights=False,
                mlp_type="standard",
                memory_slots=0,
                episodic_size=0,
                use_predictive=False,
                use_symbolic=False,
                use_causal=False,
                use_standard_attention=True,
                **head_config,
            )
            for param in head_model.parameters():
                param.requires_grad = False
            self.heads = head_model

    def forward(
        self,
        tokens: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        outputs = self.base_model(
            input_ids=tokens,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        h_base = outputs.hidden_states[-1]
        h = h_base
        for block in self.adapter_blocks:
            h = block(h)
        if self.adapter_scale != 1.0:
            h = h_base + self.adapter_scale * (h - h_base)

        lm_head = getattr(self.base_model, "lm_head", None)
        if lm_head is None:
            lm_head = self.base_model.get_output_embeddings()
        logits = lm_head(h)

        if self.heads is not None and (self.apply_heads_during_training or not self.training):
            logits = self.heads._apply_carry_head(tokens, logits)
        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Tensor,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stop_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> Tensor:
        self.eval()
        tokens = prompt_tokens.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(tokens)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)
            if repetition_penalty != 1.0:
                for batch_idx in range(tokens.shape[0]):
                    for prev_token in tokens[batch_idx]:
                        token_id = prev_token.item()
                        if pad_token_id is not None and token_id == pad_token_id:
                            continue
                        if next_logits[batch_idx, token_id] > 0:
                            next_logits[batch_idx, token_id] /= repetition_penalty
                        else:
                            next_logits[batch_idx, token_id] *= repetition_penalty

            if top_k > 0:
                thresh = torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits = torch.where(next_logits < thresh, torch.tensor(float("-inf"), device=next_logits.device), next_logits)

            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_logits = next_logits.masked_fill(indices_to_remove, float("-inf"))

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            if stop_token_id is not None and next_token.item() == stop_token_id:
                break
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens

    def adapter_state(self) -> Dict[str, Any]:
        return {
            "adapter_blocks": self.adapter_blocks.state_dict(),
            "adapter_scale": self.adapter_scale,
        }

