"""Offline unit tests for the E4SRec model and trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from recbole3.dataset import ITEM_ID
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import get_model_spec
from recbole3.model.e4srec import (
    E4SRecCollator,
    E4SRecConfig,
    E4SRecModel,
    E4SRecModelDataset,
    E4SRecTrainer,
    ITEM_ID_OFFSET,
    PAD_TOKEN,
)
from recbole3.model.e4srec.trainer import _load_checkpoint
from recbole3.model.sequential import BaseSequentialModelDataset, HISTORY_ITEM_IDS, SequentialModelConfig
from recbole3.trainer_config import TrainerConfig
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


NUM_ITEMS = 50
EMBED_DIM = 64
BATCH_SIZE = 3


def _make_pretrained_embeds(
    target_dir: Path,
    num_items: int = NUM_ITEMS,
    embed_dim: int = EMBED_DIM,
) -> str:
    embeds = torch.randn(num_items, embed_dim)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = str(target_dir / "item_embeds.npy")
    np.save(path, embeds.numpy())
    return path


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 byte-to-unicode mapping (avoids relying on private transformers internals)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _create_tiny_gpt2_checkpoint(model_dir: Path) -> Path:
    """Build a self-contained local GPT-2 checkpoint (model + tokenizer) with zero network access."""
    import inspect

    from transformers import GPT2Config, GPT2Model, GPT2Tokenizer

    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {tok: idx for idx, tok in enumerate(_gpt2_bytes_to_unicode().values())}
    vocab["<|endoftext|>"] = len(vocab)

    special_kwargs = dict(
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
    )
    init_params = inspect.signature(GPT2Tokenizer.__init__).parameters
    if "vocab_file" in init_params:
        # transformers 4.x slow GPT2Tokenizer takes vocab_file / merges_file paths
        vocab_file = model_dir / "vocab.json"
        merges_file = model_dir / "merges.txt"
        vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
        merges_file.write_text("#version: 0.2\n", encoding="utf-8")
        tokenizer = GPT2Tokenizer(
            vocab_file=str(vocab_file),
            merges_file=str(merges_file),
            **special_kwargs,
        )
    else:
        # transformers 5.x TokenizersBackend-based GPT2Tokenizer takes vocab / merges directly
        tokenizer = GPT2Tokenizer(
            vocab=vocab,
            merges=[],
            **special_kwargs,
        )
    tokenizer.save_pretrained(model_dir)

    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_positions=128,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    GPT2Model(config).save_pretrained(model_dir)
    return model_dir


def _mock_records() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {ITEM_ID: 5, HISTORY_ITEM_IDS: (1, 2, 3)},
            {ITEM_ID: 10, HISTORY_ITEM_IDS: (4, 5, 6, 7)},
            {ITEM_ID: 3, HISTORY_ITEM_IDS: (8,)},
        ]
    )


class _MockPreparedData:
    def get_num_users(self) -> int:
        return 10

    def get_num_items(self) -> int:
        return NUM_ITEMS


def _tiny_e4srec_config(checkpoint: Path, embed_path: str, **overrides) -> E4SRecConfig:
    defaults = dict(
        name="e4srec",
        history_max_length=10,
        base_model=str(checkpoint),
        load_in_8bit=False,
        load_in_4bit=False,
        torch_dtype="float32",
        use_gradient_checkpointing=False,
        lora_r=4,
        lora_alpha=4,
        lora_dropout=0.0,
        lora_target_modules=("c_attn",),
        item_embed_path=embed_path,
        item_embed_dim=EMBED_DIM,
        instruction_text="Predict next item.",
        prompt_template="{instruction}",
        response_split="\nResponse:",
    )
    defaults.update(overrides)
    return E4SRecConfig(**defaults)


@pytest.fixture(scope="module")
def tiny_gpt2_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("transformers")
    return _create_tiny_gpt2_checkpoint(tmp_path_factory.mktemp("tiny_gpt2"))


@pytest.fixture(scope="module")
def tiny_e4srec_model(
    tiny_gpt2_checkpoint: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> E4SRecModel:
    pytest.importorskip("peft")
    embed_path = _make_pretrained_embeds(tmp_path_factory.mktemp("e4srec_embeds"))
    model = E4SRecModel(_tiny_e4srec_config(tiny_gpt2_checkpoint, embed_path))
    model.ensure_initialized(_MockPreparedData())
    return model


@pytest.fixture
def mock_data() -> _MockPreparedData:
    return _MockPreparedData()


@pytest.fixture
def model_config() -> E4SRecConfig:
    return E4SRecConfig()


# ---------------------------------------------------------------------------
# Config, exports, and collator tests (no model/peft needed)
# ---------------------------------------------------------------------------


def test_e4srec_config_exports_and_registration() -> None:
    cfg = E4SRecConfig()
    assert isinstance(cfg, SequentialModelConfig)
    assert issubclass(E4SRecModelDataset, BaseSequentialModelDataset)
    assert (cfg.name, cfg.history_max_length, cfg.lora_r, cfg.lora_alpha) == ("e4srec", 50, 16, 16)
    assert cfg.load_in_8bit is True and cfg.load_in_4bit is False
    assert "{instruction}" in cfg.prompt_template
    assert (ITEM_ID_OFFSET, PAD_TOKEN) == (1, 0)

    spec = get_model_spec("e4srec")
    assert (spec.config_cls, spec.model_cls, spec.model_data_cls, spec.trainer_cls) == (
        E4SRecConfig,
        E4SRecModel,
        E4SRecModelDataset,
        E4SRecTrainer,
    )


class TestCollators:
    def test_train_and_eval_collator_shapes_masks_and_offset(self, model_config: E4SRecConfig, mock_data: _MockPreparedData) -> None:
        train_collator = E4SRecCollator(model_config, prepared_data=mock_data)
        batch = train_collator(_mock_records())
        assert batch["input_ids"].shape == (BATCH_SIZE, 4)
        assert batch["attention_mask"].tolist() == [
            [1, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 0, 0, 0],
        ]
        assert batch["labels"].tolist() == [5 + ITEM_ID_OFFSET, 10 + ITEM_ID_OFFSET, 3 + ITEM_ID_OFFSET]

        # Framework ID 0 -> internal ID 1; shorter sequence right-padded with PAD_TOKEN (0).
        zero_batch = train_collator(
            pd.DataFrame([{ITEM_ID: 0, HISTORY_ITEM_IDS: (0,)}, {ITEM_ID: 1, HISTORY_ITEM_IDS: (0, 1)}])
        )
        assert zero_batch["input_ids"][0].tolist() == [1, PAD_TOKEN]
        assert zero_batch["labels"].tolist() == [1, 2]

        eval_collator = E4SRecCollator(model_config, prepared_data=mock_data, include_labels=False)
        eval_batch = eval_collator(_mock_records())
        assert "labels" not in eval_batch and "input_ids" in eval_batch and "attention_mask" in eval_batch

    def test_collator_truncation_empty_history_and_list_input(self, model_config: E4SRecConfig, mock_data: _MockPreparedData) -> None:
        short_collator = E4SRecCollator(E4SRecConfig(history_max_length=2), prepared_data=mock_data)
        trunc_batch = short_collator(pd.DataFrame([{ITEM_ID: 99, HISTORY_ITEM_IDS: (10, 20, 30, 40)}]))
        assert trunc_batch["input_ids"][0].tolist() == [31, 41]
        assert trunc_batch["attention_mask"][0].tolist() == [1, 1]

        collator = E4SRecCollator(model_config, prepared_data=mock_data)
        empty_batch = collator(pd.DataFrame([{ITEM_ID: 7, HISTORY_ITEM_IDS: ()}]))
        assert empty_batch["input_ids"].shape == (1, 0)
        assert empty_batch["attention_mask"].sum().item() == 0

        list_batch = collator([{ITEM_ID: 1, HISTORY_ITEM_IDS: (0,)}, {ITEM_ID: 2, HISTORY_ITEM_IDS: (0, 1)}])
        assert list_batch["input_ids"].shape == (2, 2)
        assert list_batch["labels"].tolist() == [2, 3]


# ---------------------------------------------------------------------------
# Model init, forward, state_dict, and predict tests (offline tiny GPT-2)
# ---------------------------------------------------------------------------


class TestE4SRecModelInitAndStateDict:
    def test_lazy_init_shapes_idempotency_and_frozen_embeds(
        self,
        tiny_e4srec_model: E4SRecModel,
        mock_data: _MockPreparedData,
    ) -> None:
        uninit = E4SRecModel(E4SRecConfig())
        assert uninit._num_items == 0
        assert not hasattr(uninit, "llm_model") or uninit.llm_model is None

        assert tiny_e4srec_model._num_items == NUM_ITEMS
        tiny_e4srec_model.ensure_initialized(mock_data)  # idempotent
        assert tiny_e4srec_model.score.out_features == NUM_ITEMS + 1
        assert tiny_e4srec_model.input_embeds.weight.shape == (NUM_ITEMS + 1, EMBED_DIM)
        assert not tiny_e4srec_model.input_embeds.weight.requires_grad
        assert tiny_e4srec_model._instruct_ids.shape[0] == 1 and tiny_e4srec_model._instruct_ids.numel() > 0
        assert tiny_e4srec_model._response_ids.shape[0] == 1 and tiny_e4srec_model._response_ids.numel() > 0

    def test_state_dict_excludes_frozen_llm_backbone_and_keeps_lora_and_projections(
        self,
        tiny_e4srec_model: E4SRecModel,
    ) -> None:
        sd = tiny_e4srec_model.state_dict()
        assert any("lora" in key for key in sd)
        assert any(key.startswith("input_proj.") for key in sd)
        assert any(key.startswith("score.") for key in sd)
        frozen_llm_keys = [key for key in sd if key.startswith("llm_model.") and "lora" not in key]
        assert frozen_llm_keys == []

    def test_padding_embedding_equals_mean_of_pretrained_items(
        self,
        tiny_gpt2_checkpoint: Path,
        tmp_path: Path,
    ) -> None:
        pytest.importorskip("peft")
        embed_path = _make_pretrained_embeds(tmp_path)
        expected_pad = torch.as_tensor(np.load(embed_path), dtype=torch.float32)[:NUM_ITEMS].mean(dim=0)

        model = E4SRecModel(_tiny_e4srec_config(tiny_gpt2_checkpoint, embed_path))
        model.ensure_initialized(_MockPreparedData())
        assert torch.allclose(model.input_embeds.weight[0], expected_pad, atol=1e-5)


class TestE4SRecForwardAndPredict:
    def test_forward_with_and_without_labels_empty_history_and_backward(
        self,
        tiny_e4srec_model: E4SRecModel,
        model_config: E4SRecConfig,
        mock_data: _MockPreparedData,
    ) -> None:
        train_batch = E4SRecCollator(model_config, prepared_data=mock_data)(_mock_records())
        eval_batch = E4SRecCollator(model_config, prepared_data=mock_data, include_labels=False)(_mock_records())
        empty_batch = E4SRecCollator(model_config, prepared_data=mock_data)(
            pd.DataFrame([{ITEM_ID: 7, HISTORY_ITEM_IDS: ()}])
        )

        tiny_e4srec_model.eval()
        with torch.no_grad():
            no_label_out = tiny_e4srec_model(**eval_batch)
            empty_out = tiny_e4srec_model.forward(**empty_batch)
        assert "loss" not in no_label_out and no_label_out["logits"].shape == (BATCH_SIZE, NUM_ITEMS + 1)
        assert empty_out["logits"].shape == (1, NUM_ITEMS + 1)

        try:
            tiny_e4srec_model.train()
            tiny_e4srec_model.zero_grad(set_to_none=True)
            outputs = tiny_e4srec_model.forward(**train_batch)
            loss = tiny_e4srec_model.compute_loss(train_batch, outputs)
            assert loss is outputs.loss and loss.requires_grad
            loss.backward()
            assert tiny_e4srec_model.input_proj.weight.grad is not None
            assert tiny_e4srec_model.score.weight.grad is not None
        finally:
            tiny_e4srec_model.zero_grad(set_to_none=True)
            tiny_e4srec_model.eval()

    def test_predict_full_exclusion_sampled_clamping_and_id_roundtrip(
        self,
        tiny_e4srec_model: E4SRecModel,
        model_config: E4SRecConfig,
        mock_data: _MockPreparedData,
    ) -> None:
        collator = E4SRecCollator(model_config, prepared_data=mock_data, include_labels=False)
        batch = collator(_mock_records())

        tiny_e4srec_model.eval()
        with torch.no_grad():
            full_preds = tiny_e4srec_model.predict(batch, k=5)
            assert full_preds.shape == (BATCH_SIZE, 5)
            assert full_preds.dtype == torch.long
            assert (full_preds >= 0).all() and (full_preds < NUM_ITEMS).all()

            exclude_ids = torch.tensor([[0, 0], [0, 0], [0, 0]])
            exclude_mask = torch.tensor([[True, False], [True, False], [True, False]])
            excl_preds = tiny_e4srec_model.predict(batch, k=10, exclude_item_ids=exclude_ids, exclude_mask=exclude_mask)
            for row in excl_preds.tolist():
                assert 0 not in row

            candidates = torch.tensor([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10], [0, 1, 2, 3, 4]])
            sampled_preds = tiny_e4srec_model.predict(batch, k=3, candidate_item_ids=candidates)
            assert sampled_preds.shape == (BATCH_SIZE, 3)
            for b in range(BATCH_SIZE):
                assert set(sampled_preds[b].tolist()).issubset(set(candidates[b].tolist()))

            clamped = tiny_e4srec_model.predict(batch, k=NUM_ITEMS + 10)
            assert clamped.shape == (BATCH_SIZE, NUM_ITEMS)

            single_batch = collator(pd.DataFrame([{ITEM_ID: 5, HISTORY_ITEM_IDS: (0, 1, 2)}]))
            assert single_batch["input_ids"][0, :3].tolist() == [1, 2, 3]
            roundtrip = tiny_e4srec_model.predict(single_batch, k=NUM_ITEMS)
            assert (roundtrip >= 0).all() and (roundtrip < NUM_ITEMS).all()


# ---------------------------------------------------------------------------
# Checkpoint, trainer, and device_map tests
# ---------------------------------------------------------------------------


class TestE4SRecCheckpointAndTrainer:
    def test_safetensors_save_and_load_checkpoint_roundtrip(
        self,
        tiny_e4srec_model: E4SRecModel,
        model_config: E4SRecConfig,
        mock_data: _MockPreparedData,
        tmp_path: Path,
    ) -> None:
        safetensors_torch = pytest.importorskip("safetensors.torch")
        batch = E4SRecCollator(model_config, prepared_data=mock_data)(_mock_records())

        tiny_e4srec_model.eval()
        with torch.no_grad():
            original_logits = tiny_e4srec_model.forward(**batch)["logits"].clone()

        ckpt_dir = tmp_path / "checkpoint"
        ckpt_dir.mkdir()
        safetensors_torch.save_file(tiny_e4srec_model.state_dict(), str(ckpt_dir / "model.safetensors"))
        assert (ckpt_dir / "model.safetensors").exists()

        # Perturb a trainable weight and verify _load_checkpoint restores exact logits.
        with torch.no_grad():
            tiny_e4srec_model.score.weight.add_(1.0)
        _load_checkpoint(tiny_e4srec_model, ckpt_dir)

        with torch.no_grad():
            reloaded_logits = tiny_e4srec_model.forward(**batch)["logits"]
        assert torch.allclose(original_logits, reloaded_logits, atol=1e-4)

    def test_trainer_evaluation_stage_and_missing_checkpoint_guard(
        self,
        tiny_gpt2_checkpoint: Path,
        tmp_path: Path,
    ) -> None:
        pytest.importorskip("peft")
        safetensors_torch = pytest.importorskip("safetensors.torch")

        eval_cfg = full_eval_config(metrics=(MetricSpec(name="recall", ks=(3,)), MetricSpec(name="ndcg", ks=(3,))))
        prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=eval_cfg)
        embed_path = _make_pretrained_embeds(tmp_path / "embeds", num_items=prepared.get_num_items())

        cfg_missing = _tiny_e4srec_config(
            tiny_gpt2_checkpoint,
            embed_path,
            pipeline_stage="evaluation",
            checkpoint_path="",
        )
        e4s_data = E4SRecModelDataset.from_task_dataset(prepared, model_config=cfg_missing)
        model = E4SRecModel(cfg_missing)
        trainer = E4SRecTrainer(TrainerConfig(batch_size=2, mixed_precision="no", eval=eval_cfg))

        with pytest.raises(ValueError, match="checkpoint_path is required"):
            trainer.run(model, e4s_data, output_dir=tmp_path / "out_missing")

        ckpt_dir = tmp_path / "ckpt"
        ckpt_dir.mkdir()
        model.ensure_initialized(e4s_data)
        safetensors_torch.save_file(model.state_dict(), str(ckpt_dir / "model.safetensors"))
        model.config.checkpoint_path = str(ckpt_dir)

        result = trainer.run(model, e4s_data, output_dir=tmp_path / "out_eval")
        assert result["test"]["protocol"] == "full"
        assert "recall@3" in result["test"]["metrics"]
        assert "ndcg@3" in result["test"]["metrics"]


class TestDeviceMapResolution:
    def test_single_gpu_and_cpu_without_local_rank(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LOCAL_RANK", raising=False)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert E4SRecModel._resolve_device_map("auto") is None

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert E4SRecModel._resolve_device_map("auto") == {"": 0}

    @pytest.mark.parametrize(("local_rank", "device_map", "expected_rank"), [("1", "auto", 1), ("2", "sequential", 2)])
    def test_ddp_with_local_rank_pins_device(
        self,
        monkeypatch: pytest.MonkeyPatch,
        local_rank: str,
        device_map: str,
        expected_rank: int,
    ) -> None:
        monkeypatch.setenv("LOCAL_RANK", local_rank)
        seen_devices: list[int] = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "set_device", lambda rank: seen_devices.append(int(rank)))

        assert E4SRecModel._resolve_device_map(device_map) == {"": expected_rank}
        assert seen_devices == [expected_rank]
