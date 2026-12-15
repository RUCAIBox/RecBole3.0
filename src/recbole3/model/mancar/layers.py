"""Swing-prompted, fixed-step ManCAR reasoning."""

# Adapted from FuCongResearchSquad/ManCAR at 0a259aa (MIT, see __init__.py).

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from recbole3.model.rearec.layers import TransformerEncoder

from .config import ManCARConfig

MAX_ITEM_SEQ_LEN = 50


class ThoughtAdapter(nn.Module):
    """Match the latent token norm to the item manifold before feedback."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(hidden_size))

    def forward(self, state: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
        return F.normalize(state, dim=-1) * target_norm * self.scale


class ManCAREncoder(nn.Module):
    def __init__(self, config: ManCARConfig):
        super().__init__()
        dim = config.embedding_dim
        self.reference_mode = config.reference_mode
        self.reason_step = config.reason_step
        self.noise_factor = config.noise_factor
        # The shared stack handles per-layer KV caches. ManCAR uses RMSNorm
        # on the two residuals and LayerNorm on the encoder inputs.
        self.transformer = TransformerEncoder(
            config.num_layers, config.num_heads, dim, config.inner_size,
            config.dropout, config.dropout, config.hidden_act, config.rms_norm_eps,
        )
        for layer in self.transformer.layers:
            layer.attention.layer_norm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            layer.ffn.layer_norm = nn.RMSNorm(dim, eps=config.rms_norm_eps)
            if config.hidden_act == "gelu":
                layer.ffn.act_fn = F.gelu
        self.input_norm = nn.LayerNorm(dim, eps=1e-12)
        self.dropout = nn.Dropout(config.dropout)
        if self.reason_step:
            self.reason_pos_emb = nn.Embedding(self.reason_step, dim)
        self.adapter = ThoughtAdapter(dim)

    def forward(
        self,
        inputs: torch.Tensor,
        padding: torch.Tensor,
        item_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = inputs.size(0)
        noisy = self.training and self.noise_factor > 0 and self.reason_step > 0
        if noisy:
            inputs = inputs.repeat(2, 1, 1)
            padding = padding.repeat(2, 1)

        # The prefix is bidirectional. Only the newest token queries the
        # cache thereafter, so a single additive key mask suffices throughout.
        if self.reference_mode:
            # ManCAR 0a259aa casts the additive mask to bool before adding
            # it to attention logits. Keep that bias only for reference runs.
            mask = padding.to(inputs.dtype)
        else:
            mask = inputs.new_zeros(padding.shape).masked_fill(padding, torch.finfo(inputs.dtype).min)
        mask = mask[:, None, None, :]
        caches = None
        outputs = []
        target_norm = item_embeddings.norm(dim=-1).mean()
        for step in range(self.reason_step + 1):
            token = self.dropout(self.input_norm(inputs))
            if self.reference_mode and step:
                # TransformerBlockv2 feeds the same incremental token to
                # each layer, updating its own KV cache independently.
                for i, layer in enumerate(self.transformer.layers):
                    hidden, caches[i] = layer(token, mask, caches[i])
            else:
                hidden, caches = self.transformer(token, mask, caches)
            last = hidden[:batch_size, -1:, :]
            outputs.append(last)
            if step == self.reason_step:
                break
            inputs = self.adapter(last, target_norm) + self.reason_pos_emb.weight[step]
            if noisy:
                noise = torch.randn_like(inputs) * self.noise_factor
                inputs = torch.cat((inputs, inputs + noise), dim=0)
            if self.reference_mode:
                # Original history lengths stay fixed as the latent suffix grows.
                start = padding.size(1) - MAX_ITEM_SEQ_LEN
                mask = torch.cat((mask[..., :start], F.pad(mask[..., start:], (1, 0), value=1.0)), dim=-1)
            else:
                mask = F.pad(mask, (0, 1), value=0.0)
        return torch.cat(outputs, dim=1)
