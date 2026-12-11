from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from recbole3.dataset import (
    BaseDatasetParser,
    BaseTaskDataset,
    ITEM_ID,
    LABEL,
    ParsedData,
    SEEN_ITEM_IDS,
    SplitConfig,
    TIMESTAMP,
    USER_ID,
)
from recbole3.dataset.base import DatasetConfig
from recbole3.model import HISTORY_ITEM_IDS, HISTORY_TIMESTAMPS, HSTUConfig, HSTUModel, HSTUModelDataset, get_model_spec
from recbole3.model.hstu.config import HSTU_PADDING_ITEM_ID
from recbole3.model.hstu.data import HSTUEvalCollator, HSTUTrainCollator
from recbole3.model.hstu.model import RelativeBucketedTimeAndPositionBasedBias
from recbole3.run import compose_config, run_experiment
from recbole3.trainer import Trainer, TrainerConfig
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config, write_hydra_stub_configs


@dataclass(slots=True)
class MissingTimestampDatasetConfig(DatasetConfig):
    name: str = field(default="missing_timestamp_dataset", metadata={"help": "Dataset with one missing timestamp."})
    split: SplitConfig = field(
        default_factory=lambda: SplitConfig(
            strategy="leave_one_out",
            order="chronological",
            per_user=True,
            valid_holdout_num=1,
            test_holdout_num=1,
        )
    )


class MissingTimestampParser(BaseDatasetParser):
    def parse(self) -> ParsedData:
        interactions = pd.DataFrame(
            [
                {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: None, LABEL: 1.0},
                {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 1.0},
                {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0},
            ]
        )
        users = pd.DataFrame([{USER_ID: 0}])
        items = pd.DataFrame([{ITEM_ID: 0}, {ITEM_ID: 1}, {ITEM_ID: 2}])
        return ParsedData(interactions=interactions, user_table=users, item_table=items)


class MissingTimestampDataset(BaseTaskDataset):
    config_cls = MissingTimestampDatasetConfig
    parser_cls = MissingTimestampParser


def _block_fbgemm_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import_module = importlib.import_module

    def fake_import_module(name: str, package: str | None = None):
        if name == "fbgemm_gpu":
            raise ImportError("No module named 'fbgemm_gpu'")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)


def test_hstu_model_dataset_builds_histories_with_timestamps_across_splits() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())

    hstu_data = HSTUModelDataset.from_task_dataset(
        prepared,
        model_config=HSTUConfig(history_max_length=2),
    )

    assert hstu_data.get_train_dataset().frame[
        [USER_ID, ITEM_ID, TIMESTAMP, LABEL, HISTORY_ITEM_IDS, HISTORY_TIMESTAMPS]
    ].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 1.0, HISTORY_ITEM_IDS: (0,), HISTORY_TIMESTAMPS: (1.0,)},
        {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0, HISTORY_ITEM_IDS: (4,), HISTORY_TIMESTAMPS: (1.0,)},
    ]
    eval_columns = [USER_ID, ITEM_ID, TIMESTAMP, LABEL, SEEN_ITEM_IDS, HISTORY_ITEM_IDS, HISTORY_TIMESTAMPS]
    assert hstu_data.get_eval_dataset("valid").frame[eval_columns].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1), HISTORY_ITEM_IDS: (0, 1), HISTORY_TIMESTAMPS: (1.0, 2.0)},
        {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5), HISTORY_ITEM_IDS: (4, 5), HISTORY_TIMESTAMPS: (1.0, 2.0)},
    ]
    assert hstu_data.get_eval_dataset("test").frame[eval_columns].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1, 2), HISTORY_ITEM_IDS: (1, 2), HISTORY_TIMESTAMPS: (2.0, 3.0)},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5, 6), HISTORY_ITEM_IDS: (5, 6), HISTORY_TIMESTAMPS: (2.0, 3.0)},
    ]


def test_hstu_model_dataset_rejects_missing_timestamps() -> None:
    prepared = MissingTimestampDataset(MissingTimestampDatasetConfig()).prepare(eval_config=full_eval_config())

    with pytest.raises(ValueError, match="timestamp"):
        HSTUModelDataset.from_task_dataset(prepared, model_config=HSTUConfig(history_max_length=2))


def test_hstu_collators_pad_history_sequences() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    hstu_data = HSTUModelDataset.from_task_dataset(prepared, model_config=HSTUConfig(history_max_length=2))
    train_records = hstu_data.get_train_dataset().frame.reset_index(drop=True)
    eval_records = hstu_data.get_eval_dataset("test").frame

    train_batch = HSTUTrainCollator(HSTUConfig(history_max_length=2), prepared_data=hstu_data)(train_records)
    eval_batch = HSTUEvalCollator(HSTUConfig(history_max_length=2), prepared_data=hstu_data)(eval_records)

    assert train_batch["history_lengths"].tolist() == [1, 1]
    assert train_batch["history_item_ids"].tolist() == [[0, 1], [4, 5]]
    assert train_batch["history_timestamps"].tolist() == [[1.0, 2.0], [1.0, 2.0]]
    assert train_batch["item_id"].tolist() == [1, 5]

    assert eval_batch["history_lengths"].tolist() == [2, 2]
    assert eval_batch["history_item_ids"].tolist() == [[1, 2, HSTU_PADDING_ITEM_ID], [5, 6, HSTU_PADDING_ITEM_ID]]
    assert eval_batch["history_timestamps"].tolist() == [[2.0, 3.0, 4.0], [2.0, 3.0, 4.0]]


def test_hstu_model_registration_and_retrieval_trainer_registration_exist() -> None:
    model_spec = get_model_spec("hstu")
    assert model_spec.config_cls is HSTUConfig
    assert model_spec.trainer_cls is Trainer
    assert model_spec.trainer_config_cls is TrainerConfig


def test_hstu_model_requires_fbgemm_gpu_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_fbgemm_gpu(monkeypatch)
    with pytest.raises(RuntimeError, match="fbgemm-gpu"):
        HSTUModel(HSTUConfig())


def test_hstu_ensure_initialized_is_idempotent_and_guards_num_items(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(HSTUModel, "_require_runtime_support", lambda self: None)
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    model = HSTUModel(
        HSTUConfig(
            history_max_length=2,
            embedding_dim=8,
            num_layers=1,
            num_heads=1,
            attention_dim=4,
            linear_hidden_dim=4,
            num_time_buckets=8,
        )
    )
    assert sum(p.numel() for p in model.parameters()) == 0

    model.ensure_initialized(prepared)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count > 0

    model.ensure_initialized(prepared)
    assert sum(p.numel() for p in model.parameters()) == param_count

    with pytest.raises(ValueError, match="num_items="):
        model._ensure_initialized(prepared.get_num_items() + 1)


def test_hstu_predict_supports_sampled_full_and_normalized_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(HSTUModel, "_require_runtime_support", lambda self: None)
    model = HSTUModel(HSTUConfig(history_max_length=2, normalize_embeddings=False, temperature=1.0))
    model._num_items = 5
    model._item_embeddings = nn.Embedding(6, 2, padding_idx=HSTU_PADDING_ITEM_ID)
    with torch.no_grad():
        model._item_embeddings.weight.copy_(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [4.0, 1.0],
                    [3.0, 0.0],
                    [1.0, 5.0],
                    [0.0, 2.0],
                ]
            )
        )
    model._empty_history_embedding = nn.Parameter(torch.zeros(2))
    monkeypatch.setattr(
        HSTUModel,
        "_encode_user_embeddings",
        lambda self, batch: torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
    )
    batch = {
        "history_item_ids": torch.zeros((2, 0), dtype=torch.long),
        "history_timestamps": torch.zeros((2, 0), dtype=torch.float32),
        "history_lengths": torch.zeros(2, dtype=torch.long),
    }

    sampled_pred = model.predict(batch, k=2, candidate_item_ids=torch.tensor([[0, 1, 2], [0, 3, 4]], dtype=torch.long))
    full_pred = model.predict(
        batch,
        k=2,
        exclude_item_ids=torch.tensor([[1], [3]], dtype=torch.long),
        exclude_mask=torch.tensor([[True], [True]], dtype=torch.bool),
    )

    assert sampled_pred.tolist() == [[1, 2], [3, 4]]
    assert full_pred.tolist() == [[2, 3], [4, 1]]

    # With L2 normalization, unit-aligned item 2 ([3, 0] -> [1, 0]) outranks item 1 ([4, 1]).
    model.config.normalize_embeddings = True
    normalized_pred = model.predict(batch, k=2, candidate_item_ids=torch.tensor([[0, 1, 2], [0, 3, 4]], dtype=torch.long))
    assert normalized_pred.tolist() == [[2, 1], [4, 3]]


def test_hstu_compute_loss_supports_sampled_and_full_softmax(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(HSTUModel, "_require_runtime_support", lambda self: None)
    model = HSTUModel(HSTUConfig(history_max_length=2, normalize_embeddings=False, temperature=1.0, num_negatives=3))
    model._num_items = 3
    model._item_embeddings = nn.Embedding(4, 2, padding_idx=HSTU_PADDING_ITEM_ID)
    with torch.no_grad():
        model._item_embeddings.weight.copy_(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [-1.0, 0.0],
                ]
            )
        )

    negative_item_ids = torch.tensor(
        [
            [1, 0, 2],
            [2, 1, 0],
            [0, 2, 1],
        ],
        dtype=torch.long,
    )

    def fake_randint(low, high, size, *, device=None, dtype=None, **kwargs):
        del kwargs
        assert (low, high, tuple(size)) == (0, 3, (3, 3))
        return negative_item_ids.to(device=device, dtype=dtype or torch.long)

    monkeypatch.setattr(torch, "randint", fake_randint)
    batch = {
        HISTORY_ITEM_IDS: torch.tensor([[0, 1, 2], [1, 0, 0]], dtype=torch.long),
        "history_lengths": torch.tensor([2, 1], dtype=torch.long),
    }
    sequence_embeddings = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]],
            [[1.0, 1.0], [8.0, 8.0], [7.0, 7.0]],
        ],
        dtype=torch.float32,
    )

    sampled_loss = model.compute_loss(batch, {"sequence_embeddings": sequence_embeddings})

    flat_prediction_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    positive_item_ids = torch.tensor([1, 2, 0], dtype=torch.long)
    real_item_embeddings = model._item_embeddings.weight[1:]
    positive_logits = torch.sum(flat_prediction_embeddings * real_item_embeddings[positive_item_ids], dim=1)
    negative_logits = torch.einsum("bd,bkd->bk", flat_prediction_embeddings, real_item_embeddings[negative_item_ids])
    negative_logits = negative_logits.masked_fill(negative_item_ids == positive_item_ids.unsqueeze(1), -5e4)
    expected_sampled = F.cross_entropy(
        torch.cat([positive_logits.unsqueeze(1), negative_logits], dim=1),
        torch.zeros(3, dtype=torch.long),
    )
    assert torch.isfinite(sampled_loss)
    assert sampled_loss.item() == pytest.approx(expected_sampled.item())

    # Full-softmax mode (num_negatives <= 0) scores against all real item embeddings.
    model.config.num_negatives = -1
    full_loss = model.compute_loss(batch, {"sequence_embeddings": sequence_embeddings})
    expected_full = F.cross_entropy(flat_prediction_embeddings @ real_item_embeddings.T, positive_item_ids)
    assert torch.isfinite(full_loss)
    assert full_loss.item() == pytest.approx(expected_full.item())


def test_hstu_relative_bias_shapes_and_length_guard() -> None:
    bias = RelativeBucketedTimeAndPositionBasedBias(max_sequence_length=4, num_time_buckets=8)
    timestamps = torch.tensor([[1.0, 10.0, 100.0], [5.0, 5.0, 50.0]], dtype=torch.float32)

    out = bias(timestamps)
    assert out.shape == (2, 3, 3)
    assert torch.isfinite(out).all()

    with pytest.raises(ValueError, match="max_sequence_length"):
        bias(torch.zeros((1, 5), dtype=torch.float32))


def test_hstu_eval_encode_uses_query_timestamp_without_target_item(monkeypatch: pytest.MonkeyPatch) -> None:
    records = pd.DataFrame(
        [
            {
                USER_ID: 0,
                ITEM_ID: 0,
                TIMESTAMP: 10,
                LABEL: 1.0,
                HISTORY_ITEM_IDS: (0,),
                HISTORY_TIMESTAMPS: (5.0,),
            }
        ]
    )
    batch = HSTUEvalCollator(HSTUConfig(history_max_length=2), prepared_data=object())(records)
    assert batch[HISTORY_ITEM_IDS].tolist() == [[0, HSTU_PADDING_ITEM_ID]]
    assert batch[HISTORY_TIMESTAMPS].tolist() == [[5.0, 10.0]]

    monkeypatch.setattr(HSTUModel, "_require_runtime_support", lambda self: None)
    monkeypatch.setattr(
        HSTUModel,
        "_complete_cumsum",
        lambda self, lengths: torch.cat([lengths.new_zeros(1), torch.cumsum(lengths.to(torch.int32), dim=0)]),
    )
    model = HSTUModel(HSTUConfig(history_max_length=2, normalize_embeddings=False, temperature=1.0))
    model._num_items = 2
    model._item_embeddings = nn.Embedding(3, 2, padding_idx=HSTU_PADDING_ITEM_ID)
    with torch.no_grad():
        model._item_embeddings.weight.copy_(torch.tensor([[0.0, 0.0], [3.0, 4.0], [9.0, 9.0]]))
    model._empty_history_embedding = nn.Parameter(torch.zeros(2))

    captured: dict[str, torch.Tensor] = {}

    class CapturePreprocessor(nn.Module):
        def forward(self, *, past_lengths, past_ids, past_embeddings, past_payloads):
            del past_payloads
            captured["past_lengths"] = past_lengths.detach().cpu()
            captured["past_ids"] = past_ids.detach().cpu()
            return past_lengths, past_embeddings, {}

    class CaptureEncoder(nn.Module):
        def forward(self, *, x, x_offsets, all_timestamps, invalid_attn_mask):
            del x_offsets, invalid_attn_mask
            captured["all_timestamps"] = all_timestamps.detach().cpu()
            return x

    model._input_preprocessor = CapturePreprocessor()
    model._encoder = CaptureEncoder()

    user_embeddings = model._encode_user_embeddings(batch)

    assert captured["past_lengths"].tolist() == [2]
    assert captured["past_ids"].tolist() == [[1, HSTU_PADDING_ITEM_ID]]
    assert captured["all_timestamps"].tolist() == [[5.0, 10.0]]
    assert user_embeddings.tolist() == [[3.0, 4.0]]


def test_run_experiment_with_hstu_fails_fast_without_fbgemm_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_tables: None,
) -> None:
    _block_fbgemm_gpu(monkeypatch)
    config_dir = write_hydra_stub_configs(
        tmp_path,
        dataset_name="stub_dataset",
        model_name="hstu",
        dataset_yaml="\n".join(
            [
                "name: stub_dataset",
                f"processed_dir: {(tmp_path / 'processed').as_posix()}",
                "split:",
                "  strategy: leave_one_out",
                "  order: chronological",
                "  per_user: true",
                "  valid_holdout_num: 1",
                "  test_holdout_num: 1",
            ]
        ),
        model_yaml="\n".join(
            [
                "# @package _global_",
                "",
                "model:",
                "  name: hstu",
                "  history_max_length: 2",
                "  embedding_dim: 8",
                "  num_layers: 1",
                "  num_heads: 1",
                "  attention_dim: 4",
                "  linear_hidden_dim: 4",
                "  linear_dropout_rate: 0.0",
                "  attn_dropout_rate: 0.0",
                "  temperature: 1.0",
                "  normalize_embeddings: false",
                "  num_time_buckets: 16",
                "trainer:",
                "  batch_size: 2",
                "  shuffle: false",
                "  optimizer:",
                "    name: SGD",
                "    kwargs:",
                "      lr: 0.001",
                "  eval:",
                "    protocol: full",
                "    metrics:",
                "      - name: recall",
                "        ks: [3]",
            ]
        ),
    )

    with pytest.raises(RuntimeError, match="fbgemm-gpu"):
        run_experiment(compose_config(config_dir=config_dir))


def test_hstu_real_fbgemm_forward_loss_backward_and_predict() -> None:
    pytest.importorskip("fbgemm_gpu")
    required_ops = ("asynchronous_complete_cumsum", "dense_to_jagged", "jagged_to_padded_dense")
    if not hasattr(torch.ops, "fbgemm") or any(not hasattr(torch.ops.fbgemm, op) for op in required_ops):
        pytest.skip("Required torch.ops.fbgemm jagged operators are unavailable.")

    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    hstu_data = HSTUModelDataset.from_task_dataset(prepared, model_config=HSTUConfig(history_max_length=2))
    model = HSTUModel(
        HSTUConfig(
            history_max_length=2,
            embedding_dim=8,
            num_layers=1,
            num_heads=2,
            attention_dim=4,
            linear_hidden_dim=4,
            linear_dropout_rate=0.0,
            attn_dropout_rate=0.0,
            num_negatives=-1,
            num_time_buckets=8,
        )
    )
    train_collator = model.build_train_collator(hstu_data)
    eval_collator = model.build_eval_collator(hstu_data)

    train_batch = train_collator(hstu_data.get_train_dataset().frame.reset_index(drop=True))
    outputs = model.forward(train_batch)
    loss = model.compute_loss(train_batch, outputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)

    model.eval()
    eval_batch = eval_collator(hstu_data.get_eval_dataset("test").frame)
    preds = model.predict(eval_batch, k=3)
    assert preds.shape == (2, 3)
