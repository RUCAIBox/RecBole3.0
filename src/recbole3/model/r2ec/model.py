"""Gemma language and retrieval heads, adapted from RRec (MIT, see __init__.py)."""

from __future__ import annotations

import torch
from transformers import Gemma2ForCausalLM


class R2ecModel(Gemma2ForCausalLM):
    """Use the same Gemma weights to generate profiles and encode users or items."""

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, labels=None,
        return_causal_output=True, return_with_last_hidden_states=False,
        logits_to_keep=0, **kwargs,
    ):
        if not return_causal_output:
            if not return_with_last_hidden_states:
                raise ValueError("Select causal output, retrieval embeddings or both.")
            hidden = self.model(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                use_cache=False, output_attentions=False, output_hidden_states=False, return_dict=False,
            )[0]
        else:
            if return_with_last_hidden_states:
                kwargs.update(output_hidden_states=True, return_dict=True)
            # Transformers 4.48 names the retained suffix num_logits_to_keep.
            kwargs.setdefault("num_logits_to_keep", logits_to_keep)
            output = super().forward(
                input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                labels=labels, **kwargs,
            )
            if not return_with_last_hidden_states:
                return output
            hidden = output.hidden_states[-1]

        # The token before the first pad, or the final token for an unpadded row.
        last = (input_ids.eq(self.config.pad_token_id).int().argmax(-1) - 1) % input_ids.size(-1)
        pooled = hidden[torch.arange(input_ids.size(0), device=hidden.device), last.to(hidden.device)]
        return (output, pooled) if return_causal_output else pooled
