from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from transformers import (
    GenerationConfig,
    LogitsProcessorList,
    Qwen2Config,
    Qwen2ForCausalLM,
    StoppingCriteriaList,
)
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.generation.beam_search import BeamScorer, BeamSearchScorer
from transformers.generation.utils import (
    ALL_CACHE_NAMES,
    GenerateBeamDecoderOnlyOutput,
)
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2PreTrainedModel,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

try:
    from transformers.generation.utils import _split_model_inputs, stack_model_outputs
except ImportError:  # pragma: no cover - removed in transformers >= 4.55
    _split_model_inputs = None  # type: ignore[assignment]
    stack_model_outputs = None  # type: ignore[assignment]

try:
    from transformers.cache_utils import SlidingWindowCache
except ImportError:  # pragma: no cover - removed in newer transformers versions
    SlidingWindowCache = ()  # type: ignore[assignment]

_DECODER_LAYER_PARAMS = frozenset(inspect.signature(Qwen2DecoderLayer.forward).parameters)

from recbole3.model.base import BaseCollator, BaseRetrievalModel
from recbole3.model.care.config import CAREConfig
from recbole3.model.care.data import (
    CAREEvalCollator,
    CAREModelDataset,
    CARETigerEvalCollator,
    CARETigerTrainCollator,
    CARETokenCodec,
    CARETrainCollator,
)
from recbole3.model.sequential import HISTORY_ITEM_IDS


@dataclass
class CausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    cache_position: Optional[torch.LongTensor] = None
    position_ids: Optional[torch.LongTensor] = None
    attention_mask: Optional[torch.LongTensor] = None
    inputs_embeds: Optional[torch.FloatTensor] = None


class Qwen2Model_AdaptiveAttn_Custom(Qwen2PreTrainedModel):
    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.test = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        attention_mask_dict: dict = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask, attention_mask_dict, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_kwargs: dict[str, Any] = {
                    "attention_mask": causal_mask,
                    "position_ids": position_ids,
                    "use_cache": use_cache,
                    "cache_position": cache_position,
                    "position_embeddings": position_embeddings,
                    **flash_attn_kwargs,
                }
                if "past_key_values" in _DECODER_LAYER_PARAMS:
                    layer_kwargs["past_key_values"] = past_key_values
                else:
                    layer_kwargs["past_key_value"] = past_key_values
                if "output_attentions" in _DECODER_LAYER_PARAMS:
                    layer_kwargs["output_attentions"] = output_attentions
                layer_outputs = decoder_layer(hidden_states, **layer_kwargs)
            if isinstance(layer_outputs, tuple):
                hidden_states = layer_outputs[0]
                if output_attentions and len(layer_outputs) > 1:
                    all_self_attns += (layer_outputs[1],)
            else:
                hidden_states = layer_outputs

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        output = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
        return output if return_dict else output.to_tuple()

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        attention_mask_dict: dict,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool,
    ):
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)
        using_sliding_window_cache = isinstance(past_key_values, SlidingWindowCache)

        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        if using_sliding_window_cache or using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            attention_mask_dict,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
            config=self.config,
            past_key_values=past_key_values,
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu"]
            and not output_attentions
        ):
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)
        return causal_mask

    def update_attention_mask_stragety(self, mode, test=False):
        if mode == "hard":
            self._build_stage_attention_mask_across_items_fast = self._build_stage_attention_mask_across_items_fast_V2
        else:
            raise NotImplementedError
        self.test = test

    def _visible_prompt_columns(
        self,
        *,
        attention_mask: torch.Tensor | None,
        row: int,
        input_len: int,
        len_identifier: int,
        stage_idx: int,
        progressive: bool,
        device: torch.device,
    ) -> torch.Tensor:
        if attention_mask is None:
            if not progressive:
                return torch.arange(input_len, device=device, dtype=torch.long)
            num_items = input_len // len_identifier
            code_pos = torch.arange(len_identifier, device=device).repeat(num_items)
            visible = (code_pos < stage_idx + 1).nonzero(as_tuple=True)[0]
            return torch.cat([visible, torch.tensor([input_len - 1], device=device, dtype=torch.long)])

        valid_cols = attention_mask[row, :input_len].to(dtype=torch.bool).nonzero(as_tuple=True)[0].to(device=device)
        if valid_cols.numel() == 0:
            return valid_cols
        if not progressive:
            return valid_cols

        special_col = valid_cols[-1:]
        history_cols = valid_cols[:-1]
        usable = int(history_cols.numel()) // int(len_identifier) * int(len_identifier)
        if usable <= 0:
            return special_col
        history_cols = history_cols[-usable:]
        level_ids = torch.arange(usable, device=device) % int(len_identifier)
        visible_history = history_cols[level_ids < int(stage_idx) + 1]
        return torch.cat([visible_history, special_col])

    def _build_stage_attention_mask_across_items_fast_V2(
        self,
        batch_size: int,
        input_len: int,
        len_identifier: int,
        generation_code_idx_start_from_1: int,
        query_list: list,
        progressive_list: list,
        dtype: torch.dtype,
        device: torch.device,
        attention_mask: torch.Tensor | None = None,
    ):
        if not self.test:
            stage_lens = [q + 1 for q in query_list]
            total_reason_tokens = sum(stage_lens)
            total_len = input_len + total_reason_tokens
        else:
            stage_idx = generation_code_idx_start_from_1 - 1
            total_len = input_len + sum(q + 1 for q in query_list[:stage_idx]) + query_list[stage_idx]

        min_val = torch.finfo(dtype).min
        zero_val = torch.zeros((), dtype=dtype, device=device)
        mask = torch.full((batch_size, 1, total_len, total_len), fill_value=min_val, dtype=dtype, device=device)

        base_causal = torch.tril(torch.ones(input_len, input_len, device=device, dtype=torch.bool))
        mask[:, :, :input_len, :input_len] = torch.where(
            base_causal,
            zero_val,
            mask[:, :, :input_len, :input_len],
        )

        if attention_mask is None:
            prompt_valid = torch.ones((batch_size, input_len), dtype=torch.bool, device=device)
        else:
            prompt_valid = attention_mask[:, :input_len].to(device=device, dtype=torch.bool)
        if input_len > 0:
            cum_valid = prompt_valid.long().cumsum(dim=1)
            total_valid = cum_valid[:, -1:]
            is_special = prompt_valid & (cum_valid == total_valid)
            is_history = prompt_valid & ~is_special
            hist_count = (total_valid - 1).clamp_min(0)
            usable = (hist_count // int(len_identifier)) * int(len_identifier)
            skip = hist_count - usable
            hist_idx = cum_valid - 1
            in_usable = is_history & (hist_idx >= skip)
            level_ids = (hist_idx - skip) % int(len_identifier)
        else:
            is_special = prompt_valid
            in_usable = prompt_valid
            level_ids = torch.zeros((batch_size, 0), dtype=torch.long, device=device)

        reasoning_start = input_len
        cur_ptr = input_len
        for k in range(generation_code_idx_start_from_1):
            n_query = query_list[k]
            start = cur_ptr
            end = start + n_query + 1
            q_start = start
            q_end = start + n_query

            if n_query > 0:
                if bool(progressive_list[k]):
                    stage_visible = is_special | (in_usable & (level_ids < int(k) + 1))
                else:
                    stage_visible = prompt_valid
                mask[:, :, q_start:q_end, :input_len] = torch.where(
                    stage_visible[:, None, None, :],
                    zero_val,
                    mask[:, :, q_start:q_end, :input_len],
                )
                if q_start > reasoning_start:
                    mask[:, :, q_start:q_end, reasoning_start:q_start] = 0
                local_q_causal = torch.tril(torch.ones(n_query, n_query, device=device, dtype=torch.bool))
                mask[:, :, q_start:q_end, q_start:q_end] = torch.where(
                    local_q_causal,
                    zero_val,
                    mask[:, :, q_start:q_end, q_start:q_end],
                )

            if (not self.test) or (k < generation_code_idx_start_from_1 - 1):
                gold_pos = end - 1
                mask[:, :, gold_pos, : gold_pos + 1] = 0
            cur_ptr = end
        return mask

    def _prepare_4d_causal_attention_mask_with_cache_position(
        self,
        attention_mask: torch.Tensor,
        attention_mask_dict: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        device: torch.device,
        cache_position: torch.Tensor,
        batch_size: int,
        config: Qwen2Config,
        past_key_values: Cache,
    ):
        spec = None
        if isinstance(attention_mask_dict, dict) and "input_len" in attention_mask_dict:
            spec = attention_mask_dict
            causal_mask = self._build_stage_attention_mask_across_items_fast(
                batch_size=batch_size,
                input_len=spec["input_len"],
                len_identifier=spec["len_identifier"],
                generation_code_idx_start_from_1=spec["generation_code_idx_start_from_1"],
                query_list=spec["query_list"],
                progressive_list=spec["progressive_list"],
                dtype=dtype,
                device=device,
                attention_mask=attention_mask if isinstance(attention_mask, torch.Tensor) else None,
            )

        if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 2:
            valid = attention_mask.to(dtype=torch.bool)
            causal_mask = causal_mask.masked_fill(~valid[:, None, None, :], torch.finfo(causal_mask.dtype).min)

        if self.test and spec is not None and spec["generation_code_idx_start_from_1"] > 1:
            causal_mask = causal_mask[
                :, :, -(spec["query_list"][spec["generation_code_idx_start_from_1"] - 1] + 1):, :
            ]
        return causal_mask


class CARE(Qwen2ForCausalLM):
    """CARE: multiple query vectors for parallel reasoning per identifier code."""

    def __init__(
        self,
        config,
        query_list=[1, 1, 1, 1],
        identifier_len=4,
        query_div_scale=0,
        progressive_attn=None,
        progressive_list=[True, True, True, True],
        attention_strategy=None,
        use_cache=True,
    ):
        super().__init__(config)

        if not hasattr(config, "progressive_attn"):
            if progressive_attn:
                self.model = Qwen2Model_AdaptiveAttn_Custom(config)
                self.model.update_attention_mask_stragety(attention_strategy)
        else:
            if config.progressive_attn:
                self.model = Qwen2Model_AdaptiveAttn_Custom(config)
                self.model.update_attention_mask_stragety(config.attention_strategy, getattr(config, "test", False))

        self.identifier_len = identifier_len
        self.train_use_cache = use_cache

        if hasattr(config, "query_list"):
            self.n_query = sum(config.query_list)
            self.query_list = list(config.query_list)
            self.progressive_list = list(config.progressive_list)
        else:
            self.n_query = sum(query_list)
            self.query_list = list(query_list)
            self.progressive_list = list(progressive_list)

        if self.n_query:
            self.query_vector = nn.Embedding(self.n_query, self.model.config.hidden_size)
        if self.n_query == 0:
            zeros = torch.zeros(1, self.model.config.hidden_size)
            self.query_vector = nn.Embedding.from_pretrained(zeros, freeze=True)

        self.query_div_scale = query_div_scale

    def fixed_cross_entropy(self, source, target, num_items_in_batch: int = None, ignore_index: int = -100, **kwargs):
        source = source.float()
        target = target.to(source.device)
        reduction = "sum" if num_items_in_batch is not None else "mean"
        loss = nn.functional.cross_entropy(source, target, ignore_index=ignore_index, reduction=reduction)
        if reduction == "sum":
            loss = loss / num_items_in_batch
        return loss

    def update_config(self, query_list, progressive_list):
        self.n_query = sum(query_list)
        self.query_list = list(query_list)
        self.progressive_list = list(progressive_list)
        self.config.progressive_list = list(progressive_list)
        self.config.query_list = list(query_list)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if labels is not None:
            return self.forward_training(input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs)
        return self.forward_inference(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    def forward_training(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        self.model.test = False

        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        for code_idx in range(self.identifier_len):
            reasoning_step = self.query_list[code_idx]
            lookup_idx = torch.arange(sum(self.query_list[:code_idx]), sum(self.query_list[:code_idx]) + reasoning_step)
            lookup_idx = lookup_idx.to(inputs_embeds.device).unsqueeze(0).repeat(inputs_embeds.shape[0], 1)
            query_vector = self.query_vector(lookup_idx)
            inputs_embeds = torch.cat([inputs_embeds, query_vector], dim=1)

            gold_code_idx = labels[:, code_idx : code_idx + 1]
            gold_code_emb = self.model.get_input_embeddings()(gold_code_idx)
            inputs_embeds = torch.cat([inputs_embeds, gold_code_emb], dim=1)
            added_mask = torch.ones(
                (attention_mask.shape[0], reasoning_step + 1),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([attention_mask, added_mask], dim=1)

        attention_mask_dict = {
            "input_len": input_ids.size(1),
            "len_identifier": self.identifier_len,
            "generation_code_idx_start_from_1": self.identifier_len,
            "query_list": self.query_list,
            "progressive_list": self.progressive_list,
        }

        model_kwargs: dict[str, Any] = {
            "input_ids": None,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "inputs_embeds": inputs_embeds,
            "use_cache": use_cache,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
            "return_dict": return_dict,
            "cache_position": cache_position,
        }
        if isinstance(self.model, Qwen2Model_AdaptiveAttn_Custom):
            model_kwargs["attention_mask_dict"] = attention_mask_dict
        outputs = self.model(**model_kwargs)
        hidden_states = outputs[0]

        input_len = input_ids.size(1)
        pred_positions = []
        for code_idx in range(self.identifier_len):
            pred_pos = input_len + sum(self.query_list[:code_idx]) + code_idx + self.query_list[code_idx] - 1
            pred_positions.append(pred_pos)
        pred_positions = torch.tensor(pred_positions, device=hidden_states.device)
        selected_logits = self.lm_head(hidden_states[:, pred_positions, :])
        targets = labels[:, :-1]

        logits_flat = selected_logits.view(-1, self.config.vocab_size)
        targets_flat = targets.reshape(-1)
        loss = self.fixed_cross_entropy(source=logits_flat, target=targets_flat, num_items_in_batch=len(targets_flat))

        qv = F.normalize(self.query_vector.weight, dim=1)
        sim_matrix = torch.matmul(qv, qv.T)
        eye = torch.eye(sim_matrix.size(0), device=qv.device).bool()
        sim_matrix = sim_matrix.masked_fill(eye, 0.0)
        loss = loss + self.query_div_scale * sim_matrix.mean()

        return CausalLMOutputWithPast(
            loss=loss,
            logits=selected_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def forward_inference(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        code_idx: Optional[int] = None,
        **kwargs,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        self.model.test = True

        code_idx = min(code_idx, self.identifier_len - 1)
        if input_ids is not None:
            assert code_idx == 0
        n_query = self.query_list[code_idx]

        if code_idx == 0:
            inputs_embeds = self.model.get_input_embeddings()(input_ids)
            if position_ids is None:
                if attention_mask is not None:
                    position_ids = attention_mask.long().cumsum(-1) - 1
                    position_ids.masked_fill_(attention_mask == 0, 1)
                else:
                    position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).repeat(input_ids.shape[0], 1)
            if cache_position is None:
                cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
            cache_position = torch.cat(
                [cache_position, torch.arange(cache_position.shape[0], cache_position.shape[0] + n_query).to(cache_position.device)],
                dim=0,
            )
            add_tensor = torch.arange(1, n_query + 1, device=position_ids.device)
            position_ids = torch.cat([position_ids, add_tensor + position_ids[:, -1:]], dim=1)
        else:
            if position_ids is None:
                if attention_mask is not None:
                    position_ids = attention_mask.long().cumsum(-1) - 1
                    position_ids.masked_fill_(attention_mask == 0, 1)
                    position_ids = position_ids[:, -1:]
                elif cache_position is not None:
                    position_ids = cache_position[-1:].view(1, 1).repeat(inputs_embeds.shape[0], 1)
                else:
                    position_ids = torch.zeros((inputs_embeds.shape[0], 1), dtype=torch.long, device=inputs_embeds.device)
            position_ids = position_ids[:, -1:].repeat(1, n_query + 1)
            for idx in range(n_query + 1):
                position_ids[:, idx] = position_ids[:, idx] + (idx + 1)
            if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
                past = past_key_values.get_seq_length()
            elif cache_position is not None:
                past = int(cache_position[-1].item()) + 1
            else:
                past = inputs_embeds.shape[1]
            cache_position = torch.arange(past, past + 1 + n_query, device=inputs_embeds.device)

        lookup_idx = torch.arange(sum(self.query_list[:code_idx]), sum(self.query_list[:code_idx]) + self.query_list[code_idx])
        lookup_idx = lookup_idx.to(inputs_embeds.device).unsqueeze(0).repeat(inputs_embeds.shape[0], 1)
        query_vector = self.query_vector(lookup_idx)
        inputs_embeds = torch.cat([inputs_embeds, query_vector], dim=1)

        input_len = attention_mask.size(1) - (sum(self.query_list[:code_idx]) + code_idx)
        added_mask = torch.ones(
            (attention_mask.shape[0], self.query_list[code_idx]),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        attention_mask = torch.cat([attention_mask, added_mask], dim=1)

        attention_mask_dict = {
            "input_len": input_len,
            "len_identifier": self.identifier_len,
            "generation_code_idx_start_from_1": code_idx + 1,
            "query_list": self.query_list,
            "progressive_list": self.progressive_list,
        }

        model_kwargs: dict[str, Any] = {
            "input_ids": None,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "inputs_embeds": inputs_embeds,
            "use_cache": use_cache,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
            "return_dict": return_dict,
            "cache_position": cache_position,
        }
        if isinstance(self.model, Qwen2Model_AdaptiveAttn_Custom):
            model_kwargs["attention_mask_dict"] = attention_mask_dict
        outputs = self.model(**model_kwargs)
        hidden_states = outputs[0]
        reason_states = hidden_states[:, -1:, :]
        logits = self.lm_head(reason_states)
        logits = torch.mean(logits, dim=1, keepdim=True)

        return CausalLMOutputWithPast(
            loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cache_position=cache_position,
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
        )

    def _beam_search(
        self,
        input_ids: torch.LongTensor,
        beam_scorer: BeamScorer | None = None,
        logits_processor: LogitsProcessorList | None = None,
        stopping_criteria: StoppingCriteriaList | None = None,
        generation_config: GenerationConfig | None = None,
        synced_gpus: bool = False,
        **model_kwargs,
    ):
        if isinstance(beam_scorer, LogitsProcessorList):
            synced_gpus = bool(generation_config) if isinstance(generation_config, bool) else synced_gpus
            generation_config = stopping_criteria  # type: ignore[assignment]
            stopping_criteria = logits_processor  # type: ignore[assignment]
            logits_processor = beam_scorer
            beam_scorer = None

        generation_config = generation_config if generation_config is not None else self.generation_config
        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
        if beam_scorer is None:
            num_beams = int(generation_config.num_beams)
            if input_ids.shape[0] % num_beams != 0:
                raise ValueError(
                    "Expanded input batch size must be divisible by generation_config.num_beams, "
                    f"got batch={input_ids.shape[0]}, num_beams={num_beams}."
                )
            beam_scorer = BeamSearchScorer(
                batch_size=input_ids.shape[0] // num_beams,
                num_beams=num_beams,
                device=input_ids.device,
                length_penalty=float(generation_config.length_penalty),
                do_early_stopping=generation_config.early_stopping,
                num_beam_hyps_to_keep=int(generation_config.num_return_sequences),
                max_length=getattr(generation_config, "max_length", None),
            )

        pad_token_id = getattr(generation_config, "_pad_token_tensor", None)
        if pad_token_id is None and generation_config.pad_token_id is not None:
            pad_token_id = torch.tensor(generation_config.pad_token_id, dtype=torch.long, device=input_ids.device)
        eos_token_id = getattr(generation_config, "_eos_token_tensor", None)
        if eos_token_id is None and generation_config.eos_token_id is not None:
            eos_raw = generation_config.eos_token_id
            eos_list = [eos_raw] if isinstance(eos_raw, int) else list(eos_raw)
            eos_token_id = torch.tensor(eos_list, dtype=torch.long, device=input_ids.device)
        output_attentions = generation_config.output_attentions
        output_hidden_states = generation_config.output_hidden_states
        output_scores = generation_config.output_scores
        output_logits = generation_config.output_logits
        return_dict_in_generate = generation_config.return_dict_in_generate
        sequential = generation_config.low_memory
        do_sample = generation_config.do_sample

        batch_size = len(beam_scorer._beam_hyps)
        num_beams = beam_scorer.num_beams
        batch_beam_size, cur_len = input_ids.shape
        if len(inspect.signature(self._get_initial_cache_position).parameters) >= 3:
            model_kwargs = self._get_initial_cache_position(input_ids.shape[1], input_ids.device, model_kwargs)
        else:
            model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)

        if num_beams * batch_size != batch_beam_size:
            raise ValueError(
                f"Batch dimension of `input_ids` should be {num_beams * batch_size}, but is {batch_beam_size}."
            )

        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        beam_indices = (
            tuple(() for _ in range(batch_beam_size)) if (return_dict_in_generate and output_scores) else None
        )
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=input_ids.device)
        beam_scores[:, 1:] = -1e9
        beam_scores = beam_scores.view((batch_size * num_beams,))

        this_peer_finished = False
        decoder_prompt_len = input_ids.shape[-1]
        code_idx = 0
        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
            model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

            if sequential:
                if _split_model_inputs is None or stack_model_outputs is None:
                    raise NotImplementedError("low_memory sequential beam search is unavailable in this transformers version.")
                inputs_per_sub_batches = _split_model_inputs(
                    model_inputs,
                    split_size=batch_size,
                    full_batch_size=batch_beam_size,
                    config=self.config.get_text_config(),
                )
                outputs_per_sub_batch = [
                    self.forward_inference(**inputs_per_sub_batch, return_dict=True, code_idx=code_idx)
                    for inputs_per_sub_batch in inputs_per_sub_batches
                ]
                outputs = stack_model_outputs(outputs_per_sub_batch, self.config.get_text_config())
            else:
                outputs = self.forward_inference(**model_inputs, return_dict=True, code_idx=code_idx)

            code_idx += 1
            model_kwargs["cache_position"] = outputs.cache_position
            model_kwargs["position_ids"] = outputs.position_ids
            model_kwargs["attention_mask"] = outputs.attention_mask
            model_kwargs["inputs_embeds"] = outputs.inputs_embeds

            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
                num_new_tokens=self.query_list[min(code_idx, self.identifier_len - 1)] + 1,
            )
            if synced_gpus and this_peer_finished:
                cur_len = cur_len + 1
                continue

            next_token_logits = outputs.logits[:, -1, :].clone().float()
            next_token_logits = next_token_logits.to(input_ids.device)
            next_token_scores = nn.functional.log_softmax(next_token_logits, dim=-1)
            next_token_scores_processed = logits_processor(input_ids, next_token_scores)
            next_token_scores = next_token_scores_processed + beam_scores[:, None].expand_as(next_token_scores_processed)

            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores_processed,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_hidden_states:
                    decoder_hidden_states += (outputs.hidden_states,)

            vocab_size = next_token_scores.shape[-1]
            next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)
            n_eos_tokens = eos_token_id.shape[0] if eos_token_id is not None else 0
            n_tokens_to_keep = max(2, 1 + n_eos_tokens) * num_beams
            if do_sample:
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=n_tokens_to_keep)
                next_token_scores = torch.gather(next_token_scores, -1, next_tokens)
                next_token_scores, _indices = torch.sort(next_token_scores, descending=True, dim=1)
                next_tokens = torch.gather(next_tokens, -1, _indices)
            else:
                next_token_scores, next_tokens = torch.topk(next_token_scores, n_tokens_to_keep, dim=1, largest=True, sorted=True)

            next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
            next_tokens = next_tokens % vocab_size

            beam_outputs = beam_scorer.process(
                input_ids,
                next_token_scores,
                next_tokens,
                next_indices,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
                beam_indices=beam_indices,
                decoder_prompt_len=decoder_prompt_len,
            )
            beam_scores = beam_outputs["next_beam_scores"]
            beam_next_tokens = beam_outputs["next_beam_tokens"]
            beam_idx = beam_outputs["next_beam_indices"]

            input_ids = torch.cat([input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)
            beam_next_tokens_embeds = self.model.get_input_embeddings()(beam_next_tokens.unsqueeze(-1).to(input_ids.device))
            model_kwargs["inputs_embeds"] = torch.cat(
                [model_kwargs["inputs_embeds"][beam_idx, ...], beam_next_tokens_embeds], dim=1
            )
            del outputs

            if model_kwargs.get("past_key_values", None) is not None:
                pkv = model_kwargs["past_key_values"]
                if hasattr(pkv, "reorder_cache"):
                    pkv.reorder_cache(beam_idx)
                elif hasattr(pkv, "batch_select_indices"):
                    pkv.batch_select_indices(beam_idx)
                else:
                    model_kwargs["past_key_values"] = self._temporary_reorder_cache(pkv, beam_idx)
            if return_dict_in_generate and output_scores:
                beam_indices = tuple((beam_indices[beam_idx[i]] + (beam_idx[i],) for i in range(len(beam_indices))))

            cur_len = cur_len + 1
            if beam_scorer.is_done or all(stopping_criteria(input_ids, scores)):
                this_peer_finished = True

        sequence_outputs = beam_scorer.finalize(
            input_ids,
            beam_scores,
            next_tokens,
            next_indices,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            max_length=stopping_criteria.max_length,
            beam_indices=beam_indices,
            decoder_prompt_len=decoder_prompt_len,
        )

        if return_dict_in_generate:
            if not output_scores:
                sequence_outputs["sequence_scores"] = None
            return GenerateBeamDecoderOnlyOutput(
                sequences=sequence_outputs["sequences"],
                sequences_scores=sequence_outputs["sequence_scores"],
                scores=scores,
                logits=raw_logits,
                beam_indices=sequence_outputs["beam_indices"],
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        return sequence_outputs["sequences"]

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values=None,
        attention_mask: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        model_inputs = {}
        if getattr(self, "_supports_cache_class", True):
            model_inputs["cache_position"] = cache_position
        elif cache_position is None:
            raise NotImplementedError

        if past_key_values is not None:
            model_inputs["past_key_values"] = past_key_values
            if inputs_embeds is not None and cache_position is not None:
                inputs_embeds = inputs_embeds[:, -1:]

        input_ids_key = "input_ids"
        if inputs_embeds is not None and len(cache_position) == inputs_embeds.shape[1]:
            model_inputs[input_ids_key] = None
            model_inputs["inputs_embeds"] = inputs_embeds
            model_inputs["inputs_ids"] = input_ids
        else:
            assert input_ids is not None, "input_ids must be provided"
            model_inputs["input_ids"] = input_ids

        attention_mask_key = "attention_mask"
        position_ids_key = "position_ids"
        if (
            attention_mask is not None
            and kwargs.get(position_ids_key) is None
            and position_ids_key in set(inspect.signature(self.forward).parameters.keys())
        ):
            if attention_mask.shape[1] == input_ids.shape[1]:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                kwargs[position_ids_key] = position_ids

        for model_input_name in ["position_ids", "token_type_ids"]:
            model_input = kwargs.get(model_input_name)
            if model_input is not None:
                if past_key_values is not None:
                    current_input_length = (
                        model_inputs["inputs_embeds"].shape[1]
                        if model_inputs.get("inputs_embeds") is not None
                        else model_inputs[input_ids_key].shape[1]
                    )
                    model_input = model_input[:, -current_input_length:]
                    model_input = model_input.clone(memory_format=torch.contiguous_format)
                model_inputs[model_input_name] = model_input

        if attention_mask is not None:
            model_inputs[attention_mask_key] = attention_mask
        for key, value in kwargs.items():
            if key not in model_inputs:
                model_inputs[key] = value
        model_inputs.pop("labels", None)
        return model_inputs

    def _update_model_kwargs_for_generation(
        self,
        outputs: ModelOutput,
        model_kwargs: Dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> Dict[str, Any]:
        for possible_cache_name in ALL_CACHE_NAMES:
            if possible_cache_name in outputs:
                if possible_cache_name in ("past_buckets_states", "mems"):
                    cache_name = "past_key_values"
                else:
                    cache_name = possible_cache_name
                model_kwargs[cache_name] = getattr(outputs, possible_cache_name)
                break

        if "attention_mask" in model_kwargs:
            attention_mask = model_kwargs["attention_mask"]
            model_kwargs["attention_mask"] = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
            )

        if model_kwargs.get("use_cache", True):
            model_kwargs["cache_position"] = model_kwargs["cache_position"][-1:] + num_new_tokens
        else:
            past_positions = model_kwargs.pop("cache_position")
            new_positions = torch.arange(
                past_positions[-1] + 1, past_positions[-1] + num_new_tokens + 1, dtype=past_positions.dtype
            ).to(past_positions.device)
            model_kwargs["cache_position"] = torch.cat((past_positions, new_positions))
        return model_kwargs


class Trie(object):
    def __init__(self, sequences: List[List[int]] = []):
        self.trie_dict = {}
        self.len = 0
        if sequences:
            for sequence in sequences:
                Trie._add_to_trie(sequence, self.trie_dict)
                self.len += 1
        self.append_trie = None
        self.bos_token_id = None

    def get(self, prefix_sequence: List[int]):
        return Trie._get_from_trie(prefix_sequence, self.trie_dict, self.append_trie, self.bos_token_id)

    @staticmethod
    def _add_to_trie(sequence: List[int], trie_dict: Dict):
        if sequence:
            if sequence[0] not in trie_dict:
                trie_dict[sequence[0]] = {}
            Trie._add_to_trie(sequence[1:], trie_dict[sequence[0]])

    @staticmethod
    def _get_from_trie(prefix_sequence, trie_dict, append_trie=None, bos_token_id=None):
        if len(prefix_sequence) == 0:
            output = list(trie_dict.keys())
            if append_trie and bos_token_id in output:
                output.remove(bos_token_id)
                output += list(append_trie.trie_dict.keys())
            return output
        elif prefix_sequence[0] in trie_dict:
            return Trie._get_from_trie(prefix_sequence[1:], trie_dict[prefix_sequence[0]], append_trie, bos_token_id)
        else:
            if append_trie:
                return append_trie.get(prefix_sequence)
            return []


def prefix_allowed_tokens_fn(candidate_trie, tokenizer, special_token_for_answer="|start_of_answer|"):
    sep = tokenizer(special_token_for_answer, add_special_tokens=False)["input_ids"]
    bos = [1]

    def prefix_allowed_tokens(batch_id, sentence):
        sentence_ = bos
        for i in range(len(sentence), len(sep) - 1, -1):
            if sentence[i - len(sep):i].tolist() == sep:
                sentence_ = bos if i == len(sentence) else [1] + sentence[i:].tolist()
                break
        return candidate_trie.get(sentence_)

    return prefix_allowed_tokens


def _normalize_generated_identifier(text: Any) -> str:
    return str(text).strip().replace(" ", "").replace("\n", "").replace("\t", "")


def get_topk_results(predictions, scores, k, all_items=None, special_token_for_answer="|start_of_answer|"):
    B = len(predictions) // k
    predictions = [_normalize_generated_identifier(_.split(special_token_for_answer)[-1]) for _ in predictions]
    if all_items is not None:
        valid_items = {_normalize_generated_identifier(item) for item in all_items}
        for i, seq in enumerate(predictions):
            if seq not in valid_items:
                scores[i] = -1000
    batch_pred = []
    for b in range(B):
        batch_seqs = predictions[b * k:(b + 1) * k]
        batch_scores = scores[b * k:(b + 1) * k]
        pairs = [(a, s) for a, s in zip(batch_seqs, batch_scores)]
        results = sorted(pairs, key=lambda x: x[1], reverse=True)
        batch_pred.append([r[0] for r in results])
    return batch_pred


class CARETiger(nn.Module):
    """CARE progressive history encoding & query-anchored reasoning on TIGER's T5 encoder-decoder backbone."""

    def __init__(
        self,
        t5_config: Any,
        *,
        query_list: Sequence[int],
        progressive_list: Sequence[bool],
        progressive_attn: bool = True,
        query_div_scale: float = 0.3,
        identifier_len: int = 4,
    ) -> None:
        super().__init__()
        from transformers import T5ForConditionalGeneration

        self.t5 = T5ForConditionalGeneration(config=t5_config)
        self.identifier_len = int(identifier_len)
        self.query_list = [int(q) for q in query_list]
        self.progressive_list = [bool(p) for p in progressive_list]
        self.progressive_attn = bool(progressive_attn)
        self.query_div_scale = float(query_div_scale)
        self.n_query = sum(self.query_list)

        if self.n_query > 0:
            self.query_vector = nn.Embedding(self.n_query, int(t5_config.d_model))
            nn.init.normal_(self.query_vector.weight, mean=0.0, std=float(getattr(t5_config, "initializer_factor", 1.0)))
        else:
            zeros = torch.zeros(1, int(t5_config.d_model))
            self.query_vector = nn.Embedding.from_pretrained(zeros, freeze=True)

    def _build_stage_encoder_masks(self, attention_mask: torch.Tensor) -> list[torch.Tensor]:
        """Build per-stage encoder visibility masks (B, S_enc) for T5 cross-attention.

        Encoder input layout matches TIGER:
            [user_token, hist_0_c0, ..., hist_{m-1}_c{D-1}, eos_token, pad, ...]
        For stage k (0 <= k < identifier_len):
        - If progressive_attn and progressive_list[k]: query tokens attend to user_token,
          eos_token, and historical item codes with level < k + 1.
        - Otherwise: query tokens attend to all valid encoder tokens.
        """
        valid = attention_mask.to(dtype=torch.bool)
        if not self.progressive_attn:
            full = valid.to(dtype=torch.long)
            return [full for _ in range(self.identifier_len)]

        cum_valid = valid.long().cumsum(dim=1)
        total_valid = cum_valid[:, -1:]
        is_user = valid & (cum_valid == 1)
        is_eos = valid & (cum_valid == total_valid)
        is_history = valid & ~is_user & ~is_eos
        hist_count = (total_valid - 2).clamp_min(0)
        usable = (hist_count // self.identifier_len) * self.identifier_len
        skip = hist_count - usable
        hist_idx = cum_valid - 2
        in_usable = is_history & (hist_idx >= skip)
        level_ids = (hist_idx - skip) % self.identifier_len

        full = valid.to(dtype=torch.long)
        masks: list[torch.Tensor] = []
        for stage_idx in range(self.identifier_len):
            if self.progressive_list[stage_idx]:
                visible = is_user | is_eos | (in_usable & (level_ids < stage_idx + 1))
                masks.append(visible.to(dtype=torch.long))
            else:
                masks.append(full)
        return masks

    def _project_hidden_to_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if getattr(self.t5.config, "tie_word_embeddings", True):
            hidden_states = hidden_states * (self.t5.model_dim**-0.5)
        return self.t5.lm_head(hidden_states)

    def _diversity_loss(self) -> torch.Tensor | float:
        if self.n_query <= 0 or self.query_div_scale == 0.0:
            return 0.0
        qv = F.normalize(self.query_vector.weight, dim=1)
        sim_matrix = torch.matmul(qv, qv.T)
        eye = torch.eye(sim_matrix.size(0), device=qv.device, dtype=torch.bool)
        sim_matrix = sim_matrix.masked_fill(eye, 0.0)
        return self.query_div_scale * sim_matrix.mean()

    def forward_training(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        labels: torch.LongTensor,
    ) -> CausalLMOutputWithPast:
        batch_size, enc_len = input_ids.shape
        device = input_ids.device
        enc_out = self.t5.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        encoder_hidden_states = enc_out.last_hidden_state

        full_enc_mask = attention_mask.to(dtype=torch.long)
        stage_masks = self._build_stage_encoder_masks(attention_mask)
        shared_embed = self.t5.get_input_embeddings()
        bos_token_id = int(self.t5.config.decoder_start_token_id)
        bos_ids = torch.full((batch_size, 1), bos_token_id, dtype=torch.long, device=device)

        dec_embed_parts: list[torch.Tensor] = []
        dec_mask_parts: list[torch.Tensor] = []
        pred_positions: list[int] = []
        cur_len = 0
        query_offset = 0

        for code_idx in range(self.identifier_len):
            prev_ids = bos_ids if code_idx == 0 else labels[:, code_idx - 1 : code_idx]
            dec_embed_parts.append(shared_embed(prev_ids))
            dec_mask_parts.append(full_enc_mask.unsqueeze(1))
            cur_len += 1

            n_query = self.query_list[code_idx]
            if n_query > 0:
                q_idx = torch.arange(query_offset, query_offset + n_query, device=device, dtype=torch.long)
                q_emb = self.query_vector(q_idx).unsqueeze(0).expand(batch_size, -1, -1)
                dec_embed_parts.append(q_emb)
                dec_mask_parts.append(stage_masks[code_idx].unsqueeze(1).expand(batch_size, n_query, enc_len))
                cur_len += n_query
                query_offset += n_query

            pred_positions.append(cur_len - 1)

        dec_embeds = torch.cat(dec_embed_parts, dim=1)
        dec_enc_mask = torch.cat(dec_mask_parts, dim=1)
        dec_out = self.t5.decoder(
            inputs_embeds=dec_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=dec_enc_mask,
            use_cache=False,
            return_dict=True,
        )
        pos_tensor = torch.tensor(pred_positions, dtype=torch.long, device=device)
        selected_hidden = dec_out.last_hidden_state[:, pos_tensor, :]
        selected_logits = self._project_hidden_to_logits(selected_hidden)

        vocab_size = int(self.t5.config.vocab_size)
        ce_loss = F.cross_entropy(
            selected_logits.float().reshape(-1, vocab_size),
            labels[:, : self.identifier_len].reshape(-1).to(device=device),
            reduction="mean",
        )
        loss = ce_loss + self._diversity_loss()
        return CausalLMOutputWithPast(loss=loss, logits=selected_logits)

    @staticmethod
    def _reorder_past_key_values(past_key_values: Any, beam_idx: torch.Tensor) -> Any:
        if past_key_values is None:
            return None
        if hasattr(past_key_values, "reorder_cache"):
            past_key_values.reorder_cache(beam_idx)
            return past_key_values
        if hasattr(past_key_values, "batch_select_indices"):
            past_key_values.batch_select_indices(beam_idx)
            return past_key_values
        return tuple(
            tuple(state.index_select(0, beam_idx.to(state.device)) for state in layer_past)
            for layer_past in past_key_values
        )

    @torch.no_grad()
    def beam_search_generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        *,
        num_beams: int,
        candidate_trie: Trie,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Trie-constrained incremental beam search matching forward_training."""
        batch_size, enc_len = input_ids.shape
        device = input_ids.device
        beam_width = int(num_beams)
        vocab_size = int(self.t5.config.vocab_size)

        enc_out = self.t5.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        encoder_hidden_states = enc_out.last_hidden_state.repeat_interleave(beam_width, dim=0)
        full_enc_mask = attention_mask.to(dtype=torch.long).repeat_interleave(beam_width, dim=0)
        stage_masks = [m.repeat_interleave(beam_width, dim=0) for m in self._build_stage_encoder_masks(attention_mask)]

        shared_embed = self.t5.get_input_embeddings()
        bos_token_id = int(self.t5.config.decoder_start_token_id)
        batch_beam = batch_size * beam_width

        beam_scores = torch.full((batch_size, beam_width), -1e9, dtype=torch.float32, device=device)
        beam_scores[:, 0] = 0.0
        beam_scores = beam_scores.reshape(batch_beam)

        prev_ids = torch.full((batch_beam, 1), bos_token_id, dtype=torch.long, device=device)
        generated = torch.empty((batch_beam, 0), dtype=torch.long, device=device)
        past_key_values: Any = None
        query_offset = 0
        batch_offsets = torch.arange(batch_size, device=device, dtype=torch.long).unsqueeze(1) * beam_width

        for code_idx in range(self.identifier_len):
            step_embed_parts = [shared_embed(prev_ids)]
            step_mask_parts = [full_enc_mask.unsqueeze(1)]
            n_query = self.query_list[code_idx]
            if n_query > 0:
                q_idx = torch.arange(query_offset, query_offset + n_query, device=device, dtype=torch.long)
                q_emb = self.query_vector(q_idx).unsqueeze(0).expand(batch_beam, -1, -1)
                step_embed_parts.append(q_emb)
                step_mask_parts.append(stage_masks[code_idx].unsqueeze(1).expand(batch_beam, n_query, enc_len))
                query_offset += n_query

            step_embeds = torch.cat(step_embed_parts, dim=1)
            step_enc_mask = torch.cat(step_mask_parts, dim=1)
            dec_out = self.t5.decoder(
                inputs_embeds=step_embeds,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=step_enc_mask,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            past_key_values = dec_out.past_key_values
            step_hidden = dec_out.last_hidden_state[:, -1, :]
            step_logits = self._project_hidden_to_logits(step_hidden).float()
            log_probs = F.log_softmax(step_logits, dim=-1)

            # Constrain next token via Trie
            allowed_mask = torch.zeros((batch_beam, vocab_size), dtype=torch.bool)
            if code_idx == 0:
                root_allowed = candidate_trie.get([])
                if root_allowed:
                    allowed_mask[0::beam_width, root_allowed] = True
            else:
                gen_cpu = generated.detach().cpu().tolist()
                scores_cpu = beam_scores.detach().cpu().tolist()
                for row_idx in range(batch_beam):
                    if scores_cpu[row_idx] <= -1e8:
                        continue
                    allowed = candidate_trie.get(gen_cpu[row_idx])
                    if allowed:
                        allowed_mask[row_idx, allowed] = True

            log_probs = log_probs.masked_fill(~allowed_mask.to(device=device), float("-inf"))
            cand_scores = (beam_scores[:, None] + log_probs).view(batch_size, beam_width * vocab_size)
            next_scores, next_indices = torch.topk(cand_scores, k=beam_width, dim=-1, largest=True, sorted=True)

            local_beam_idx = torch.div(next_indices, vocab_size, rounding_mode="floor")
            next_tokens = next_indices % vocab_size
            global_beam_idx = (batch_offsets + local_beam_idx).reshape(batch_beam)

            beam_scores = next_scores.reshape(batch_beam)
            next_tokens_flat = next_tokens.reshape(batch_beam, 1)
            generated = torch.cat([generated.index_select(0, global_beam_idx), next_tokens_flat], dim=1)
            prev_ids = next_tokens_flat
            past_key_values = self._reorder_past_key_values(past_key_values, global_beam_idx)

        return generated.view(batch_size, beam_width, self.identifier_len), beam_scores.view(batch_size, beam_width)


def _max_observed_history_items(prepared_data: CAREModelDataset) -> int:
    max_history = 0
    for split in ("train", "valid", "test"):
        dataset = prepared_data.get_train_dataset() if split == "train" else prepared_data.get_eval_dataset(split)
        frame = getattr(dataset, "frame", None)
        if frame is None or HISTORY_ITEM_IDS not in frame:
            continue
        for history in frame[HISTORY_ITEM_IDS].tolist():
            max_history = max(max_history, len(history or ()))
    return max_history


class CAREModel(BaseRetrievalModel):
    """RecBole3.0 adapter wrapping CARE with Qwen2 or TIGER (T5) backbone."""

    config: CAREConfig

    def __init__(self, config: CAREConfig):
        super().__init__(config)
        self._tokenizer: Any | None = None
        self._codec: CARETokenCodec | None = None
        self._care_lm: CARE | None = None
        self._care_tiger: CARETiger | None = None
        self._prefix_fn: Callable | None = None
        self._tiger_trie: Trie | None = None

    def ensure_initialized(self, prepared_data) -> None:
        self._ensure_initialized(prepared_data)

    def build_train_collator(self, prepared_data) -> BaseCollator:
        self._ensure_initialized(prepared_data)
        if self.config.backbone == "tiger":
            return CARETigerTrainCollator(self.config, prepared_data, codec=self._codec)
        self._care_lm.model.test = False
        return CARETrainCollator(self.config, prepared_data, tokenizer=self._tokenizer, codec=self._codec)

    def build_eval_collator(self, prepared_data) -> BaseCollator:
        self._ensure_initialized(prepared_data)
        if self.config.backbone == "tiger":
            return CARETigerEvalCollator(self.config, prepared_data, codec=self._codec)
        return CAREEvalCollator(self.config, prepared_data, tokenizer=self._tokenizer, codec=self._codec)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        if self.config.backbone == "tiger":
            outputs = self._care_tiger.forward_training(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            return {"loss": outputs.loss, "logits": outputs.logits}
        self._care_lm.model.test = False
        outputs = self._care_lm.forward_training(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )
        return {"loss": outputs.loss, "logits": outputs.logits}

    def compute_loss(self, batch: Mapping[str, torch.Tensor], outputs: dict[str, Any]) -> torch.Tensor:
        del batch
        loss = outputs.get("loss")
        if loss is None:
            raise ValueError("CARE forward outputs did not include a loss.")
        return loss

    def predict(
        self,
        model_inputs: Mapping[str, torch.Tensor],
        *,
        k: int,
        candidate_item_ids: torch.Tensor | None = None,
        exclude_item_ids: torch.Tensor | None = None,
        exclude_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = model_inputs["input_ids"].device
        batch_size = int(model_inputs["input_ids"].shape[0])
        if k <= 0:
            return torch.empty((batch_size, 0), dtype=torch.long, device=device)
        if candidate_item_ids is not None:
            raise NotImplementedError("CARE supports full evaluation only.")

        if self.config.backbone == "tiger":
            return self._predict_tiger(
                model_inputs,
                k=k,
                exclude_item_ids=exclude_item_ids,
                exclude_mask=exclude_mask,
            )
        return self._predict_qwen2(
            model_inputs,
            k=k,
            exclude_item_ids=exclude_item_ids,
            exclude_mask=exclude_mask,
        )

    def _predict_tiger(
        self,
        model_inputs: Mapping[str, torch.Tensor],
        *,
        k: int,
        exclude_item_ids: torch.Tensor | None = None,
        exclude_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        codec = self._codec
        care_tiger = self._care_tiger
        device = model_inputs["input_ids"].device
        batch_size = int(model_inputs["input_ids"].shape[0])
        beam_width = max(int(k), int(self.config.num_beams))

        sequences, seq_scores = care_tiger.beam_search_generate(
            input_ids=model_inputs["input_ids"],
            attention_mask=model_inputs["attention_mask"],
            num_beams=beam_width,
            candidate_trie=self._tiger_trie,
        )
        sequences_cpu = sequences.detach().cpu().tolist()
        scores_cpu = seq_scores.detach().cpu().tolist()
        excluded = self._excluded_item_sets(exclude_item_ids, exclude_mask, batch_size=batch_size)

        predictions: list[list[int]] = []
        for row in range(batch_size):
            selected: list[int] = []
            selected_set: set[int] = set()
            for token_tuple, score in zip(sequences_cpu[row], scores_cpu[row]):
                if not math.isfinite(score):
                    continue
                item_id = codec.token_ids_to_item_id(token_tuple)
                if item_id is None or item_id in selected_set or item_id in excluded[row]:
                    continue
                selected.append(int(item_id))
                selected_set.add(int(item_id))
                if len(selected) == int(k):
                    break
            for item_id in codec.all_item_ids:
                if len(selected) == int(k):
                    break
                if item_id not in selected_set and item_id not in excluded[row]:
                    selected.append(int(item_id))
                    selected_set.add(int(item_id))
            predictions.append(selected[: int(k)])
        return torch.tensor(predictions, dtype=torch.long, device=device)

    def _predict_qwen2(
        self,
        model_inputs: Mapping[str, torch.Tensor],
        *,
        k: int,
        exclude_item_ids: torch.Tensor | None = None,
        exclude_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = model_inputs["input_ids"].device
        batch_size = int(model_inputs["input_ids"].shape[0])
        codec = self._codec
        tokenizer = self._tokenizer
        care_lm = self._care_lm
        previous_test = bool(getattr(care_lm.model, "test", False))
        previous_use_cache = bool(getattr(care_lm.config, "use_cache", True))
        care_lm.model.test = True
        care_lm.config.use_cache = True
        beam_width = max(int(k), int(self.config.num_beams))
        # CARE forward_training only supervises the identifier_len code tokens
        # (labels[:, :-1]) and never supervises EOS. Generating past identifier_len
        # runs an out-of-distribution step whose untrained EOS log-prob (~-25 +- 2)
        # corrupts beam_scores and scrambles the top-k ranking.
        effective_max_new_tokens = min(int(self.config.max_new_token), int(codec.identifier_len))

        try:
            output = care_lm.generate(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=effective_max_new_tokens,
                prefix_allowed_tokens_fn=self._require_prefix_fn(),
                num_beams=beam_width,
                num_return_sequences=beam_width,
                output_scores=True,
                return_dict_in_generate=True,
                early_stopping=True,
                do_sample=False,
            )
        finally:
            care_lm.model.test = previous_test
            care_lm.config.use_cache = previous_use_cache
        decoded = tokenizer.batch_decode(output["sequences"], skip_special_tokens=True)
        scores = output["sequences_scores"].detach().cpu().tolist()
        topk_text = get_topk_results(
            decoded,
            scores,
            beam_width,
            all_items=codec.all_items if bool(self.config.filter_items) else None,
            special_token_for_answer=self.config.special_token_for_answer,
        )
        excluded = self._excluded_item_sets(exclude_item_ids, exclude_mask, batch_size=batch_size)
        predictions: list[list[int]] = []
        for row in range(batch_size):
            selected: list[int] = []
            selected_set: set[int] = set()
            for code_text in topk_text[row]:
                item_id = codec.code_text_to_id(code_text)
                if item_id is None or item_id in selected_set or item_id in excluded[row]:
                    continue
                selected.append(int(item_id))
                selected_set.add(int(item_id))
                if len(selected) == int(k):
                    break
            for item_id in codec.all_item_ids:
                if len(selected) == int(k):
                    break
                if item_id not in selected_set and item_id not in excluded[row]:
                    selected.append(int(item_id))
                    selected_set.add(int(item_id))
            predictions.append(selected[: int(k)])
        return torch.tensor(predictions, dtype=torch.long, device=device)

    def _ensure_initialized(self, prepared_data: CAREModelDataset) -> None:
        if not hasattr(prepared_data, "care_codec"):
            raise RuntimeError("CAREModel requires CAREModelDataset prepared data.")
        codec = prepared_data.care_codec
        if self._codec is not None:
            return

        if self.config.backbone == "tiger":
            self._init_tiger_backbone(prepared_data, codec)
            return

        self._init_qwen2_backbone(codec)

    def _init_tiger_backbone(self, prepared_data: CAREModelDataset, codec: CARETokenCodec) -> None:
        from transformers import T5Config

        pad_token = 0
        base_user_token = codec.semantic_vocab_size + 1
        eos_token = base_user_token + int(self.config.n_user_tokens)
        vocab_size = eos_token + 1

        if self.config.history_max_length is None:
            max_history_items = max(_max_observed_history_items(prepared_data), 1)
        else:
            max_history_items = int(self.config.history_max_length)
        max_positions = max(
            max_history_items * codec.identifier_len + 2,
            sum(self.config.query_list) + codec.identifier_len + 2,
        )

        t5_config = T5Config(
            num_layers=int(self.config.num_layers),
            num_decoder_layers=int(self.config.num_decoder_layers),
            d_model=int(self.config.d_model),
            d_ff=int(self.config.d_ff),
            num_heads=int(self.config.num_heads),
            d_kv=int(self.config.d_kv),
            dropout_rate=float(self.config.dropout_rate),
            activation_function=str(self.config.activation_function),
            vocab_size=vocab_size,
            pad_token_id=pad_token,
            eos_token_id=eos_token,
            decoder_start_token_id=pad_token,
            feed_forward_proj=str(self.config.feed_forward_proj),
            n_positions=max_positions,
        )
        care_tiger = CARETiger(
            t5_config,
            query_list=self.config.query_list,
            progressive_list=self.config.progressive_list,
            progressive_attn=bool(self.config.progressive_attn),
            query_div_scale=float(self.config.query_div_scale),
            identifier_len=codec.identifier_len,
        )
        self._tiger_trie = Trie([list(codec.item_token_ids(item_id)) for item_id in codec.all_item_ids])
        self._codec = codec
        self._care_tiger = care_tiger

    def _init_qwen2_backbone(self, codec: CARETokenCodec) -> None:
        from transformers import AutoTokenizer, Qwen2Config

        tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model,
            model_max_length=int(self.config.model_max_length),
            padding_side="left",
            trust_remote_code=bool(self.config.trust_remote_code),
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

        new_tokens = list(codec.all_new_tokens)
        if self.config.special_token_for_answer:
            new_tokens.append(self.config.special_token_for_answer)
        tokenizer.add_tokens(sorted(set(new_tokens)))

        config = Qwen2Config.from_pretrained(self.config.base_model, trust_remote_code=bool(self.config.trust_remote_code))
        config.query_list = list(self.config.query_list)
        config.progressive_list = list(self.config.progressive_list)

        kwargs: dict[str, Any] = {
            "config": config,
            "query_list": list(self.config.query_list),
            "progressive_list": list(self.config.progressive_list),
            "progressive_attn": bool(self.config.progressive_attn),
            "attention_strategy": self.config.attention_strategy,
            "query_div_scale": float(self.config.query_div_scale),
            "identifier_len": codec.identifier_len,
            "low_cpu_mem_usage": bool(self.config.low_cpu_mem_usage),
            "trust_remote_code": bool(self.config.trust_remote_code),
        }
        dtype = _resolve_torch_dtype(self.config.torch_dtype)
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        if self.config.attn_implementation:
            kwargs["attn_implementation"] = self.config.attn_implementation

        care_lm = CARE.from_pretrained(self.config.base_model, **kwargs)
        care_lm.identifier_len = codec.identifier_len
        care_lm.update_config(list(self.config.query_list), list(self.config.progressive_list))
        care_lm.resize_token_embeddings(len(tokenizer))
        care_lm.config.pad_token_id = tokenizer.pad_token_id
        care_lm.config.eos_token_id = tokenizer.eos_token_id

        candidate_trie = Trie(
            [
                [1] + tokenizer.encode(candidate, add_special_tokens=False) + [tokenizer.eos_token_id]
                for candidate in codec.all_items
            ]
        )
        self._prefix_fn = prefix_allowed_tokens_fn(candidate_trie, tokenizer, self.config.special_token_for_answer)

        self._codec = codec
        self._tokenizer = tokenizer
        self._care_lm = care_lm

    def _require_prefix_fn(self) -> Callable:
        if self._prefix_fn is None:
            raise RuntimeError("CARE prefix function is not initialized.")
        return self._prefix_fn

    @staticmethod
    def _excluded_item_sets(exclude_item_ids, exclude_mask, *, batch_size: int) -> list[set[int]]:
        excluded = [set() for _ in range(batch_size)]
        if exclude_item_ids is None or exclude_mask is None or exclude_item_ids.numel() == 0:
            return excluded
        ids = exclude_item_ids.detach().cpu()
        mask = exclude_mask.detach().cpu().to(dtype=torch.bool)
        for row in range(min(batch_size, int(ids.shape[0]))):
            excluded[row] = {
                int(item_id)
                for item_id, keep in zip(ids[row].tolist(), mask[row].tolist())
                if keep
            }
        return excluded


def _resolve_torch_dtype(value):
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"", "none", "null"}:
        return None
    if normalized == "auto":
        return "auto"
    if normalized in {"float32", "fp32"}:
        return torch.float32
    if normalized in {"float16", "fp16", "half"}:
        return torch.float16
    if normalized in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported CARE torch_dtype: {value!r}")


__all__ = ["CAREModel", "CARE", "CARETiger", "Qwen2Model_AdaptiveAttn_Custom", "Trie", "prefix_allowed_tokens_fn"]