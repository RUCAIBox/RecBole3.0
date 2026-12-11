from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from recbole3.config import instantiate_dataclass
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import (
    CAREConfig,
    CAREModelDataset,
    CARETokenCodec,
    CARETrainer,
    CARETrainerConfig,
    HISTORY_ITEM_IDS,
    get_model_spec,
)
from recbole3.run import compose_config
from recbole3.trainer import CheckpointConfig, EarlyStoppingConfig, OptimizerConfig
from tests.test_helpers import StubDataset, StubDatasetConfig


def full_eval_config(*, exclude_history: bool = False, metrics: tuple[MetricSpec, ...] = ()) -> EvalConfig:
    return EvalConfig(protocol="full", exclude_history=exclude_history, metrics=metrics)


def _require_transformers_v4() -> Any:
    transformers = pytest.importorskip("transformers")
    major = int(str(transformers.__version__).split(".", 1)[0])
    if major >= 5:
        pytest.skip(f"CARE requires transformers<5.0, installed {transformers.__version__}.")
    return transformers


def _care_eval_config(*, exclude_history: bool = False):
    return full_eval_config(
        exclude_history=exclude_history,
        metrics=(MetricSpec(name="recall", ks=(3,)), MetricSpec(name="ndcg", ks=(3,))),
    )


def _write_sid_file(tmp_path: Path, num_items: int = 8) -> Path:
    sids = {str(item_id): [item_id // 4, (item_id // 2) % 2, item_id % 2, 0] for item_id in range(num_items)}
    path = tmp_path / "item_sids.json"
    path.write_text(json.dumps(sids), encoding="utf-8")
    return path


def _create_tiny_qwen2_checkpoint(tmp_path: Path) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    model_dir = tmp_path / "tiny_qwen2"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab = {"<|endoftext|>": 0, "<|pad|>": 1, "item": 2, "a": 3, "b": 4}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
    )
    tokenizer.save_pretrained(model_dir)

    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=False,
    )
    lm = Qwen2ForCausalLM(config)
    lm.save_pretrained(model_dir)
    return model_dir


def test_care_registration_and_yaml_instantiation() -> None:
    spec = get_model_spec("care")
    assert spec.config_cls is CAREConfig
    assert spec.model_data_cls is CAREModelDataset
    assert spec.trainer_cls is CARETrainer
    assert spec.trainer_config_cls is CARETrainerConfig

    cfg = compose_config(overrides=["model=care"])
    model_cfg = instantiate_dataclass(CAREConfig, cfg.model)
    trainer_cfg = instantiate_dataclass(CARETrainerConfig, cfg.trainer)

    assert model_cfg.name == "care"
    assert CAREConfig().name == "care"
    assert trainer_cfg.eval_batch_size == 8
    assert trainer_cfg.batch_size == 256
    assert trainer_cfg.monitor == "eval_loss"
    assert trainer_cfg.max_grad_norm == 1.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"backbone": "invalid"}, "backbone"),
        ({"query_list": (), "progressive_list": ()}, "at least one stage"),
        ({"query_list": (1, 1), "progressive_list": (True,)}, "same length"),
        ({"query_list": (1, -1, 1, 1)}, "non-negative"),
        ({"attention_strategy": "soft"}, "attention_strategy"),
        ({"num_beams": 0}, "num_beams"),
        ({"max_new_token": 0}, "max_new_token"),
        ({"backbone": "tiger", "n_user_tokens": 0}, "n_user_tokens"),
        ({"backbone": "tiger", "num_layers": 0}, "num_layers"),
        ({"backbone": "tiger", "d_model": 0}, "T5 dimensions"),
        ({"backbone": "tiger", "dropout_rate": 1.0}, "dropout_rate"),
    ],
)
def test_care_config_validation_rejects_invalid_values(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CAREConfig(**kwargs)


def test_care_codec_and_model_dataset_skips_empty_train_history(tmp_path: Path) -> None:
    sid_file = _write_sid_file(tmp_path, num_items=8)
    codec = CARETokenCodec.from_file(str(sid_file), num_items=8)
    assert codec.identifier_len == 4
    assert codec.item_codes(0) == ("<a_0>", "<b_0>", "<c_0>", "<d_0>")
    assert codec.code_text_to_id("<a_0><b_0><c_0><d_0>") == 0

    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_care_eval_config())
    care_data = CAREModelDataset.from_task_dataset(
        prepared,
        model_config=CAREConfig(sid_file=str(sid_file), history_max_length=20),
    )

    train_frame = care_data.get_train_dataset().frame
    assert len(train_frame) == 2
    assert all(len(history) > 0 for history in train_frame[HISTORY_ITEM_IDS].tolist())
    assert len(care_data.get_eval_dataset("valid")) == 2
    assert len(care_data.get_eval_dataset("test")) == 2


def test_care_vectorized_stage_attention_mask_matches_independent_reference() -> None:
    _require_transformers_v4()
    from transformers import Qwen2Config

    from recbole3.model.care.model import Qwen2Model_AdaptiveAttn_Custom

    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = Qwen2Model_AdaptiveAttn_Custom(config)
    model.update_attention_mask_stragety("hard", test=False)

    # Row 0: 2 items (8 tokens) + special token (1) -> 9 valid tokens, no left pad
    # Row 1: 4 pad + 1 item (4 tokens) + special token (1) -> 5 valid tokens
    # Row 2: 8 pad + special token (1) -> 1 valid token
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 1],
        ],
        dtype=torch.long,
    )
    query_list = [2, 1, 0, 1]
    progressive_list = [True, False, True, True]

    def _expected_visible_cols(attn_mask: torch.Tensor | None, row: int, stage_idx: int, progressive: bool) -> list[int]:
        valid = list(range(9)) if attn_mask is None else [c for c in range(9) if int(attn_mask[row, c]) == 1]
        if not progressive:
            return valid
        special = valid[-1]
        history = valid[:-1]
        usable = (len(history) // 4) * 4
        if usable == 0:
            return [special]
        history = history[-usable:]
        return [col for idx, col in enumerate(history) if (idx % 4) <= stage_idx] + [special]

    def _reference_mask(test_mode: bool, stage_count: int, attn_mask: torch.Tensor | None) -> torch.Tensor:
        input_len = 9
        batch_size = 3
        dtype = torch.float32
        if not test_mode:
            total_len = input_len + sum(q + 1 for q in query_list)
        else:
            stage_idx = stage_count - 1
            total_len = input_len + sum(q + 1 for q in query_list[:stage_idx]) + query_list[stage_idx]
        min_val = torch.finfo(dtype).min
        ref = torch.full((batch_size, 1, total_len, total_len), fill_value=min_val, dtype=dtype)
        base_causal = torch.tril(torch.ones(input_len, input_len, dtype=torch.bool))
        ref[:, :, :input_len, :input_len] = torch.where(base_causal, torch.zeros(()), ref[:, :, :input_len, :input_len])
        cur_ptr = input_len
        for k in range(stage_count):
            n_query = query_list[k]
            q_start = cur_ptr
            q_end = cur_ptr + n_query
            end = cur_ptr + n_query + 1
            for row in range(batch_size):
                cols = _expected_visible_cols(attn_mask, row, k, progressive_list[k])
                if cols:
                    ref[row, :, q_start:q_end, cols] = 0
            if q_start > input_len:
                ref[:, :, q_start:q_end, input_len:q_start] = 0
            local_q = torch.tril(torch.ones(n_query, n_query, dtype=torch.bool))
            ref[:, :, q_start:q_end, q_start:q_end] = torch.where(
                local_q, torch.zeros(()), ref[:, :, q_start:q_end, q_start:q_end]
            )
            if (not test_mode) or (k < stage_count - 1):
                gold_pos = end - 1
                ref[:, :, gold_pos, : gold_pos + 1] = 0
            cur_ptr = end
        return ref

    for test_mode, stage_count in [(False, 4), (True, 1), (True, 2), (True, 4)]:
        for mask_arg in (attention_mask, None):
            expected = _reference_mask(test_mode, stage_count, mask_arg)
            model.test = test_mode
            actual = model._build_stage_attention_mask_across_items_fast_V2(
                batch_size=3,
                input_len=9,
                len_identifier=4,
                generation_code_idx_start_from_1=stage_count,
                query_list=query_list,
                progressive_list=progressive_list,
                dtype=torch.float32,
                device=torch.device("cpu"),
                attention_mask=mask_arg,
            )
            assert torch.equal(actual, expected)


@pytest.mark.parametrize(("progressive_attn", "max_epochs"), [(True, 2), (False, 1)])
def test_care_end_to_end_train_eval_and_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    progressive_attn: bool,
    max_epochs: int,
) -> None:
    _require_transformers_v4()
    pytest.importorskip("tokenizers")
    from recbole3.model.care.model import CAREModel

    sid_file = _write_sid_file(tmp_path, num_items=8)
    base_model_dir = _create_tiny_qwen2_checkpoint(tmp_path)
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_care_eval_config(exclude_history=True))

    model_cfg = CAREConfig(
        sid_file=str(sid_file),
        base_model=str(base_model_dir),
        torch_dtype="float32",
        history_max_length=10,
        progressive_attn=progressive_attn,
        query_list=(1, 1, 1, 1),
        progressive_list=(True, True, True, True),
        num_beams=4,
        max_new_token=6,
    )
    care_data = CAREModelDataset.from_task_dataset(prepared, model_config=model_cfg)
    model = CAREModel(model_cfg)

    trainer_cfg = CARETrainerConfig(
        batch_size=2,
        eval_batch_size=1,
        max_epochs=max_epochs,
        mixed_precision="no",
        warmup_steps=1,
        lr_scheduler_type="cosine",
        save_and_eval_strategy="epoch",
        early_stopping=EarlyStoppingConfig(enabled=True, patience=2, min_delta=0.0),
        checkpoint=CheckpointConfig(save_best=True, save_last=True),
        optimizer=OptimizerConfig(name="AdamW", kwargs={"lr": 1e-4}),
        eval=_care_eval_config(exclude_history=True),
    )
    trainer = CARETrainer(trainer_cfg)
    out_dir = tmp_path / f"care_out_{progressive_attn}"
    result = trainer.run(model, care_data, output_dir=out_dir)

    assert len(result["fit"]["train_history"]) == max_epochs
    assert len(result["fit"]["valid_history"]) == max_epochs
    assert result["fit"]["valid_history"][0]["num_batches"] == 2
    assert result["test"]["num_batches"] == 2
    assert "recall@3" in result["test"]["metrics"]
    assert "ndcg@3" in result["test"]["metrics"]

    log_files = list((out_dir / "logs").glob("*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8")
    assert "--- Epochs" in log_text
    assert "Valid epoch 1:" in log_text
    assert "TEST RESULTS" in log_text

    # Verify predict() stops at identifier_len (no untrained OOD EOS step)
    captured_max_new: list[int] = []
    orig_generate = model._care_lm.generate

    def _spy_generate(*args: Any, **kwargs: Any) -> Any:
        captured_max_new.append(int(kwargs["max_new_tokens"]))
        return orig_generate(*args, **kwargs)

    monkeypatch.setattr(model._care_lm, "generate", _spy_generate)
    model_device = next(model.parameters()).device
    eval_collator = model.build_eval_collator(care_data)
    sample_batch = {
        k: v.to(model_device) if isinstance(v, torch.Tensor) else v
        for k, v in eval_collator([care_data.get_eval_dataset("test")[0]]).items()
    }
    preds = model.predict(sample_batch, k=3)
    assert preds.shape == (1, 3)
    assert captured_max_new == [4]


@pytest.mark.parametrize("query_list", [(1, 1, 1, 1), (2, 1, 0, 1)])
def test_care_tiger_progressive_masks_and_train_infer_equivalence(query_list: tuple[int, ...]) -> None:
    _require_transformers_v4()
    from transformers import T5Config

    from recbole3.model.care.model import CARETiger

    t5_cfg = T5Config(
        vocab_size=32,
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=2,
        dropout_rate=0.0,
        pad_token_id=0,
        eos_token_id=31,
        decoder_start_token_id=0,
        n_positions=64,
    )
    model = CARETiger(
        t5_cfg,
        query_list=query_list,
        progressive_list=(True, True, False, True),
        progressive_attn=True,
        query_div_scale=0.3,
        identifier_len=4,
    ).eval()

    input_ids = torch.tensor(
        [
            [30, 1, 2, 3, 4, 5, 6, 7, 8, 31],
            [30, 9, 10, 11, 12, 31, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    labels = torch.tensor([[2, 4, 6, 8], [1, 3, 5, 7]], dtype=torch.long)

    stage_masks = model._build_stage_encoder_masks(attention_mask)
    assert stage_masks[0].tolist() == [
        [1, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    ]
    assert stage_masks[1].tolist() == [
        [1, 1, 1, 0, 0, 1, 1, 0, 0, 1],
        [1, 1, 1, 0, 0, 1, 0, 0, 0, 0],
    ]
    assert stage_masks[2].tolist() == attention_mask.tolist()
    assert stage_masks[3].tolist() == attention_mask.tolist()

    with torch.no_grad():
        tr_out = model.forward_training(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        enc_h = model.t5.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        shared = model.t5.get_input_embeddings()
        pkv = None
        query_offset = 0
        step_logits = []
        for code_idx in range(4):
            prev_ids = (
                torch.zeros((2, 1), dtype=torch.long)
                if code_idx == 0
                else labels[:, code_idx - 1 : code_idx]
            )
            emb_parts = [shared(prev_ids)]
            mask_parts = [attention_mask.unsqueeze(1)]
            n_q = query_list[code_idx]
            if n_q > 0:
                q_idx = torch.arange(query_offset, query_offset + n_q, dtype=torch.long)
                emb_parts.append(model.query_vector(q_idx).unsqueeze(0).expand(2, -1, -1))
                mask_parts.append(stage_masks[code_idx].unsqueeze(1).expand(2, n_q, 10))
                query_offset += n_q
            dec_out = model.t5.decoder(
                inputs_embeds=torch.cat(emb_parts, dim=1),
                encoder_hidden_states=enc_h,
                encoder_attention_mask=torch.cat(mask_parts, dim=1),
                past_key_values=pkv,
                use_cache=True,
                return_dict=True,
            )
            pkv = dec_out.past_key_values
            step_logits.append(model._project_hidden_to_logits(dec_out.last_hidden_state[:, -1, :]))
        inf_logits = torch.stack(step_logits, dim=1)
        assert torch.allclose(tr_out.logits, inf_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("progressive_attn", "query_list"),
    [
        (True, (1, 1, 1, 1)),
        (True, (2, 1, 0, 1)),
        (False, (0, 0, 0, 0)),
    ],
)
def test_care_tiger_end_to_end_train_eval_and_logging(
    tmp_path: Path,
    progressive_attn: bool,
    query_list: tuple[int, ...],
) -> None:
    _require_transformers_v4()
    from recbole3.model.care.model import CAREModel

    sid_file = _write_sid_file(tmp_path, num_items=8)
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=_care_eval_config(exclude_history=False))

    model_cfg = CAREConfig(
        backbone="tiger",
        sid_file=str(sid_file),
        history_max_length=10,
        progressive_attn=progressive_attn,
        query_list=query_list,
        progressive_list=(True, True, True, True),
        num_beams=6,
        n_user_tokens=2,
        num_layers=2,
        num_decoder_layers=2,
        d_model=32,
        d_ff=64,
        num_heads=2,
        d_kv=16,
        dropout_rate=0.0,
    )
    care_data = CAREModelDataset.from_task_dataset(prepared, model_config=model_cfg)
    model = CAREModel(model_cfg)

    trainer_cfg = CARETrainerConfig(
        batch_size=1,
        gradient_accumulation_steps=2,
        eval_batch_size=1,
        max_epochs=1,
        mixed_precision="no",
        warmup_steps=1,
        lr_scheduler_type="cosine",
        save_and_eval_strategy="epoch",
        early_stopping=EarlyStoppingConfig(enabled=True, patience=2, min_delta=0.0),
        checkpoint=CheckpointConfig(save_best=True, save_last=True),
        optimizer=OptimizerConfig(name="AdamW", kwargs={"lr": 1e-3}),
        eval=_care_eval_config(exclude_history=False),
    )
    trainer = CARETrainer(trainer_cfg)
    out_dir = tmp_path / f"care_tiger_out_{progressive_attn}_{sum(query_list)}"
    result = trainer.run(model, care_data, output_dir=out_dir)

    assert len(result["fit"]["train_history"]) == 1
    assert len(result["fit"]["valid_history"]) == 1
    assert result["test"]["num_batches"] == 2
    assert "recall@3" in result["test"]["metrics"]
    assert "ndcg@3" in result["test"]["metrics"]
    log_files = list((out_dir / "logs").glob("*.log"))
    assert len(log_files) == 1
    assert "TEST RESULTS" in log_files[0].read_text(encoding="utf-8")
