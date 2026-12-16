from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from recbole3.dataset import ITEM_ID, SEEN_ITEM_IDS, USER_ID
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import get_model_spec
from recbole3.model.rpg import (
    RPG_INPUT_IDS,
    RPG_LABELS,
    RPG_SEQ_LENS,
    RPGConfig,
    RPGEvalCollator,
    RPGModel,
    RPGModelDataset,
    RPGSemanticTokenizer,
    RPGTrainCollator,
    RPGTrainer,
    RPGTrainerConfig,
)
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


def _write_sid_file(tmp_path: Path, *, num_items: int = 8) -> Path:
    sid_file = tmp_path / "rpg_sids.json"
    item2sids = {str(item_id): [item_id % 4, item_id // 4] for item_id in range(num_items)}
    sid_file.write_text(json.dumps(item2sids), encoding="utf-8")
    return sid_file


def _rpg_config(sid_file: Path, **overrides: Any) -> RPGConfig:
    kwargs: dict[str, Any] = {
        "semantic_id_file": str(sid_file),
        "n_codebook": 2,
        "codebook_size": 4,
        "max_item_seq_len": 2,
        "n_embd": 8,
        "n_layer": 1,
        "n_head": 1,
        "n_inner": 16,
        "resid_pdrop": 0.0,
        "embd_pdrop": 0.0,
        "attn_pdrop": 0.0,
        "temperature": 1.0,
    }
    kwargs.update(overrides)
    return RPGConfig(**kwargs)


def _mocked_rpg_model(monkeypatch: pytest.MonkeyPatch) -> RPGModel:
    model = RPGModel(RPGConfig(n_codebook=2, codebook_size=4, temperature=1.0))
    model._num_items = 3
    model._n_pred_head = 2
    model._codebook_size = 4
    model.register_buffer(
        "item_id2tokens",
        torch.tensor([[0, 0], [1, 5], [2, 6], [3, 7]], dtype=torch.long),
        persistent=False,
    )
    monkeypatch.setattr(RPGModel, "_token_logits", lambda self, batch: batch["token_logits"])
    return model


def test_rpg_model_registration_exists() -> None:
    model_spec = get_model_spec("rpg")
    assert model_spec.config_cls is RPGConfig
    assert model_spec.model_cls is RPGModel
    assert model_spec.model_data_cls is RPGModelDataset
    assert model_spec.trainer_cls is RPGTrainer
    assert model_spec.trainer_config_cls is RPGTrainerConfig


def test_rpg_model_dataset_tokenizes_train_eval_and_collators(tmp_path: Path) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    config = _rpg_config(_write_sid_file(tmp_path))

    rpg_data = RPGModelDataset.from_task_dataset(prepared, model_config=config)

    train_records = rpg_data.get_train_dataset().frame
    assert train_records[[USER_ID, ITEM_ID, RPG_INPUT_IDS, "attention_mask", RPG_LABELS, RPG_SEQ_LENS]].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 1, RPG_INPUT_IDS: [1, 0], "attention_mask": [1, 0], RPG_LABELS: [2, -100], RPG_SEQ_LENS: 1},
        {USER_ID: 1, ITEM_ID: 5, RPG_INPUT_IDS: [5, 0], "attention_mask": [1, 0], RPG_LABELS: [6, -100], RPG_SEQ_LENS: 1},
    ]

    valid_records = rpg_data.get_eval_dataset("valid").frame
    assert valid_records[[USER_ID, ITEM_ID, SEEN_ITEM_IDS, RPG_INPUT_IDS, RPG_LABELS, RPG_SEQ_LENS]].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 2, SEEN_ITEM_IDS: (0, 1), RPG_INPUT_IDS: [1, 2], RPG_LABELS: [3], RPG_SEQ_LENS: 2},
        {USER_ID: 1, ITEM_ID: 6, SEEN_ITEM_IDS: (4, 5), RPG_INPUT_IDS: [5, 6], RPG_LABELS: [7], RPG_SEQ_LENS: 2},
    ]

    train_batch = RPGTrainCollator(config, prepared_data=rpg_data)(train_records)
    assert train_batch[RPG_INPUT_IDS].tolist() == [[1, 0], [5, 0]]
    assert train_batch[RPG_LABELS].tolist() == [[2, -100], [6, -100]]

    eval_batch = RPGEvalCollator(config, prepared_data=rpg_data)(valid_records)
    assert eval_batch[RPG_INPUT_IDS].tolist() == [[1, 2], [5, 6]]
    assert eval_batch[RPG_SEQ_LENS].tolist() == [2, 2]
    assert eval_batch[RPG_LABELS].tolist() == [[3], [7]]


def test_rpg_tokenizer_sliding_window_for_long_sequences(tmp_path: Path) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    tokenizer = RPGSemanticTokenizer(_rpg_config(_write_sid_file(tmp_path), max_item_seq_len=2), prepared)

    assert tokenizer.tokenize_train_sequence([0]) == []
    examples = tokenizer.tokenize_train_sequence([0, 1, 2, 3])
    # len=4, max_len=2 -> n_return_examples = 2:
    # window 0: [0,1,2] -> inputs [1,2], labels [2,3] (all positions supervised)
    # window 1: [1,2,3] -> inputs [2,3], labels [-100,4] (only final position supervised)
    assert examples == [
        {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [2, 3], "seq_lens": 2},
        {"input_ids": [2, 3], "attention_mask": [1, 1], "labels": [-100, 4], "seq_lens": 2},
    ]


def test_rpg_predict_supports_sampled_full_and_rejects_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _mocked_rpg_model(monkeypatch)
    batch = {
        RPG_INPUT_IDS: torch.zeros((2, 1), dtype=torch.long),
        "token_logits": torch.tensor(
            [
                [10.0, 8.0, 1.0, 0.0, 10.0, 8.0, 1.0, 0.0],
                [0.0, 1.0, 9.0, 0.0, 0.0, 1.0, 9.0, 0.0],
            ]
        ),
    }

    sampled_pred = model.predict(batch, k=1, candidate_item_ids=torch.tensor([[1, 2], [0, 2]], dtype=torch.long))
    full_pred = model.predict(
        batch,
        k=2,
        exclude_item_ids=torch.tensor([[0], [2]], dtype=torch.long),
        exclude_mask=torch.tensor([[True], [True]], dtype=torch.bool),
    )
    assert sampled_pred.tolist() == [[1], [2]]
    assert full_pred.tolist() == [[1, 2], [1, 0]]
    assert model.predict(batch, k=0).shape == (2, 0)

    with pytest.raises(ValueError, match="RPG item ids must be in"):
        model.predict(
            {RPG_INPUT_IDS: torch.zeros((1, 1), dtype=torch.long), "token_logits": torch.zeros((1, 8))},
            k=1,
            candidate_item_ids=torch.tensor([[0, 3]], dtype=torch.long),
        )


def test_rpg_semantic_id_validation_metadata_and_codebook_bits(tmp_path: Path) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    sid_file = _write_sid_file(tmp_path)

    tokenizer = RPGSemanticTokenizer(_rpg_config(sid_file), prepared)
    assert tokenizer._metadata_text({"title": "Alpha", "description": "Quest"}) == "Alpha Quest"
    assert tokenizer._metadata_text({"metadata_text": "Configured text", "title": "Alpha"}) == "Configured text"

    with pytest.raises(ValueError, match="positive power of two"):
        RPGSemanticTokenizer._get_codebook_bits(3)

    with pytest.raises(FileNotFoundError, match="semantic_id_file"):
        RPGModelDataset.from_task_dataset(prepared, model_config=_rpg_config(tmp_path / "missing_sids.json"))

    item2sids = json.loads(sid_file.read_text(encoding="utf-8"))
    item2sids["0"] = [0, 4]
    sid_file.write_text(json.dumps(item2sids), encoding="utf-8")
    with pytest.raises(ValueError, match="must be in"):
        RPGModelDataset.from_task_dataset(prepared, model_config=_rpg_config(sid_file))


def test_rpg_trainer_steps_count_optimizer_steps_with_accumulation() -> None:
    trainer = RPGTrainer(RPGTrainerConfig(max_epochs=3, steps=None, gradient_accumulation_steps=4))
    assert trainer._optimizer_steps_per_epoch(10) == 3
    assert trainer._resolve_total_steps(10) == 9
    trainer.config.steps = 5
    assert trainer._resolve_epoch_count(10) == 2


def test_rpg_forward_backward_decoding_graph_and_trainer_smoke(tmp_path: Path) -> None:
    pytest.importorskip("transformers")

    eval_cfg = EvalConfig(protocol="full", metrics=(MetricSpec(name="recall", ks=(3,)),), exclude_history=False)
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=eval_cfg)
    config = _rpg_config(
        _write_sid_file(tmp_path),
        use_decoding_graph=True,
        num_beams=3,
        n_edges=3,
        propagation_steps=2,
    )
    rpg_data = RPGModelDataset.from_task_dataset(prepared, model_config=config)
    model = RPGModel(config)

    # Forward + loss + backward.
    train_batch = model.build_train_collator(rpg_data)(rpg_data.get_train_dataset().frame)
    assert model.gpt2 is not None
    assert model.gpt2.config.pad_token_id == 0
    assert model.gpt2.config.bos_token_id is None
    assert model.gpt2.config.eos_token_id == model._eos_token
    outputs = model.forward(train_batch)
    loss = model.compute_loss(train_batch, outputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    # Decoding graph build + graph_propagation prediction path.
    model.eval()
    eval_batch = model.build_eval_collator(rpg_data)(rpg_data.get_eval_dataset("valid").frame)
    with torch.no_grad(), torch.random.fork_rng():
        torch.manual_seed(0)
        preds = model.predict(eval_batch, k=2)
    assert model.init_flag is True
    assert model.adjacency is not None and model.adjacency.shape == (9, 3)
    assert preds.shape == (2, 2) and preds.dtype == torch.long
    assert 0 <= int(preds.min()) and int(preds.max()) < 8

    # 1-epoch RPGTrainer end-to-end smoke.
    trainer = RPGTrainer(
        RPGTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=1,
            steps=None,
            monitor="recall@3",
            eval=eval_cfg,
        )
    )
    result = trainer.run(RPGModel(config), rpg_data, output_dir=tmp_path / "rpg_run")
    assert len(result["fit"]["train_history"]) == 1
    assert "recall@3" in result["test"]["metrics"]
