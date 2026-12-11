from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from recbole3.dataset import ITEM_ID, LABEL, SEEN_ITEM_IDS, TIMESTAMP, USER_ID
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import HISTORY_ITEM_IDS, get_model_spec
from recbole3.model.lares import (
    LARESConfig,
    LARESEvalCollator,
    LARESModel,
    LARESModelDataset,
    LARESTrainCollator,
    LARESTrainer,
)
from recbole3.model.lares.model import (
    ContrastiveLoss,
    MultiHeadAttention,
    TransformerEncoder,
)
from recbole3.model.lares.trainer import _compute_advantages, _interleave_and_pad
from recbole3.trainer import CheckpointConfig, OptimizerConfig, TrainerConfig
from tests.stubs import StubDataset, StubDatasetConfig, StubParser, full_eval_config


def _prepared_lares_data(history_max_length: int | None = 50) -> LARESModelDataset:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    return LARESModelDataset.from_task_dataset(
        prepared,
        model_config=LARESConfig(history_max_length=history_max_length),
    )


def _initialized_model(
    num_items: int = 8,
    hidden_size: int = 16,
    n_pre_layers: int = 1,
    n_core_layers: int = 1,
    n_heads: int = 2,
    **overrides,
) -> LARESModel:
    config = LARESConfig(
        history_max_length=50,
        hidden_size=hidden_size,
        n_pre_layers=n_pre_layers,
        n_core_layers=n_core_layers,
        n_heads=n_heads,
        inner_size=64,
        hidden_dropout_prob=0.0,
        attn_dropout_prob=0.0,
        **overrides,
    )
    model = LARESModel(config)
    model._init_modules(num_items)
    return model


# ---- Registration & Config ----


def test_lares_model_registration_and_defaults() -> None:
    spec = get_model_spec("lares")
    assert spec.config_cls is LARESConfig
    assert spec.model_cls is LARESModel
    assert spec.model_data_cls is LARESModelDataset
    assert spec.trainer_cls is LARESTrainer
    assert spec.trainer_config_cls is TrainerConfig

    cfg = LARESConfig()
    assert cfg.name == "lares"
    assert cfg.history_max_length == 50
    assert cfg.hidden_size == 64
    assert cfg.n_pre_layers == 1
    assert cfg.n_core_layers == 1
    assert cfg.n_heads == 2
    assert cfg.inner_size == 256
    assert cfg.mean_recurrence == 4.0
    assert cfg.state_init_method == "normal"
    assert cfg.adapter_type == "add"
    assert cfg.tau == 0.07
    assert cfg.alpha == 0.1
    assert cfg.gamma == 0.1
    assert cfg.sem_func == "cos"
    assert cfg.same_step is True


# ---- Model Dataset & Collators ----


def test_lares_model_dataset_histories_and_same_target_index() -> None:
    lares_data = _prepared_lares_data(history_max_length=50)
    train_frame = lares_data.get_train_dataset().frame
    assert HISTORY_ITEM_IDS in train_frame.columns
    assert train_frame[HISTORY_ITEM_IDS].tolist() == [(0,), (4,)]
    assert lares_data.get_eval_dataset("valid").frame[HISTORY_ITEM_IDS].tolist() == [(0, 1), (4, 5)]
    assert lares_data.full_train_frame is not None and len(lares_data.full_train_frame) == 2
    # StubDataset train targets [1, 5] are unique -> empty same_target_index.
    assert lares_data.same_target_index == {}


def test_lares_same_target_index_populates_and_augments_shared_targets() -> None:
    class _SharedTargetParser(StubParser):
        def parse(self):
            parsed = super().parse()
            # Two users both have target item 5 in train (after histories (0,) and (4,)).
            parsed.interactions = pd.DataFrame(
                [
                    {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1, LABEL: 1.0},
                    {USER_ID: 0, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0},
                    {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0},
                    {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0},
                    {USER_ID: 1, ITEM_ID: 4, TIMESTAMP: 1, LABEL: 1.0},
                    {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0},
                    {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0},
                    {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0},
                ]
            )
            return parsed

    class _SharedTargetDataset(StubDataset):
        parser_cls = _SharedTargetParser

    prepared = _SharedTargetDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    lares_data = LARESModelDataset.from_task_dataset(prepared, model_config=LARESConfig(history_max_length=50))

    assert lares_data.same_target_index == {5: [0, 1]}
    batch = LARESTrainCollator(LARESConfig(), prepared_data=lares_data)(
        lares_data.get_train_dataset().frame.reset_index(drop=True)
    )
    # Row 0 has history [1] (item 0 + offset 1), so its same-target augmentation must come from row 1 ([5]) and vice versa.
    assert batch[HISTORY_ITEM_IDS].tolist() == [[1], [5]]
    assert batch["aug_history_item_ids"].tolist() == [[5], [1]]


def test_lares_collators_pad_train_and_eval() -> None:
    lares_data = _prepared_lares_data()
    config = LARESConfig(history_max_length=50)
    train_batch = LARESTrainCollator(config, prepared_data=lares_data)(
        lares_data.get_train_dataset().frame.reset_index(drop=True)
    )
    assert {HISTORY_ITEM_IDS, "history_lengths", ITEM_ID, "aug_history_item_ids", "aug_history_lengths"} <= set(train_batch)
    assert train_batch["history_lengths"].tolist() == [1, 1]
    assert train_batch[HISTORY_ITEM_IDS].shape[0] == 2
    assert train_batch["aug_history_item_ids"].shape[0] == 2

    eval_batch = LARESEvalCollator(config, prepared_data=lares_data)(lares_data.get_eval_dataset("test").frame)
    assert set(eval_batch) == {HISTORY_ITEM_IDS, "history_lengths"}
    assert eval_batch["history_lengths"].tolist() == [3, 3]


# ---- Building Blocks ----


def test_transformer_encoder_and_causal_attention() -> None:
    B, L, H = 2, 5, 32
    encoder = TransformerEncoder(
        n_layers=2,
        n_heads=2,
        hidden_size=H,
        inner_size=64,
        hidden_dropout_prob=0.1,
        attn_dropout_prob=0.1,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
    )
    x = torch.randn(B, L, H)
    assert encoder(x, torch.zeros(B, L, L)).shape == (B, L, H)

    mha = MultiHeadAttention(n_heads=2, hidden_size=H, attn_dropout_prob=0.0)
    tril_mask = torch.tril(torch.ones(L, L, dtype=torch.bool))
    causal = torch.zeros(B, L, L).masked_fill(~tril_mask.unsqueeze(0), float("-inf"))
    out = mha(x, x, x, causal)
    assert out.shape == (B, L, H) and not torch.isnan(out).any()


@pytest.mark.parametrize("sem_func", ["cos", "dot"])
def test_contrastive_loss_modes(sem_func: str) -> None:
    cl = ContrastiveLoss(tau=0.07, sem_func=sem_func)
    loss = cl(torch.randn(8, 32), torch.randn(8, 32))
    assert loss.ndim == 0 and torch.isfinite(loss)


# ---- LARESModel ----


def test_lares_model_lazy_init_and_embedding_offset() -> None:
    model = LARESModel(LARESConfig())
    assert model._num_items is None and model._item_emb is None

    model._init_modules(5)
    assert model._num_items == 5
    assert model._item_emb is not None and model._item_emb.weight.shape[0] == 6 and model._item_emb.padding_idx == 0
    assert model._pre_encoder is not None and model._core_encoder is not None and model._pos_emb is not None

    model._init_modules(5)  # idempotent
    with pytest.raises(ValueError, match="initialized for num_items"):
        model._init_modules(9)


def test_lares_model_forward_loss_and_predict_modes() -> None:
    model = _initialized_model(num_items=8, hidden_size=16)

    # Forward + compute_loss in train mode (with augmentation).
    model.train()
    train_batch = {
        HISTORY_ITEM_IDS: torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
        "history_lengths": torch.tensor([3, 2], dtype=torch.long),
        ITEM_ID: torch.tensor([3, 5], dtype=torch.long),
        "aug_history_item_ids": torch.tensor([[1, 2, 0], [5, 0, 0]], dtype=torch.long),
        "aug_history_lengths": torch.tensor([2, 1], dtype=torch.long),
    }
    outputs = model.forward(train_batch)
    assert outputs["user_embeddings"].shape == (2, 16)
    assert outputs["aug_user_embeddings"].shape == (2, 16)
    loss = model.compute_loss(train_batch, outputs)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0

    # Eval predict: full, history exclusion, and sampled candidates.
    model.eval()
    eval_batch = {
        HISTORY_ITEM_IDS: torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
        "history_lengths": torch.tensor([3, 2], dtype=torch.long),
    }
    with torch.no_grad():
        full_pred = model.predict(eval_batch, k=3)
        excl_pred = model.predict(
            eval_batch,
            k=3,
            exclude_item_ids=torch.tensor([[1, 2], [4, 5]], dtype=torch.long),
            exclude_mask=torch.tensor([[True, True], [True, True]], dtype=torch.bool),
        )
        candidates = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
        sampled_pred = model.predict(eval_batch, k=2, candidate_item_ids=candidates)

    assert full_pred.shape == (2, 3) and full_pred.dtype == torch.long
    assert 0 <= int(full_pred.min()) and int(full_pred.max()) < 8
    assert set(excl_pred[0].tolist()).isdisjoint({1, 2})
    assert set(excl_pred[1].tolist()).isdisjoint({4, 5})
    assert sampled_pred.shape == (2, 2)
    assert set(sampled_pred[0].tolist()) <= {0, 1, 2, 3}
    assert set(sampled_pred[1].tolist()) <= {4, 5, 6, 7}


def test_lares_recurrence_sampling_and_override() -> None:
    model = _initialized_model(num_items=8, hidden_size=16)
    model.eval()
    assert model._sample_T() == int(model.config.mean_recurrence)

    model._eval_recurrence_override = 10
    assert model._sample_T() == 10
    model._eval_recurrence_override = None
    assert model._sample_T() == int(model.config.mean_recurrence)

    model.train()
    with torch.random.fork_rng():
        torch.manual_seed(0)
        samples = [model._sample_T() for _ in range(25)]
    assert all(isinstance(s, int) and s >= 1 for s in samples)
    assert len(set(samples)) > 1


def test_lares_build_collators_initializes_model() -> None:
    lares_data = _prepared_lares_data()
    for method, cls in (("build_train_collator", LARESTrainCollator), ("build_eval_collator", LARESEvalCollator)):
        model = LARESModel(LARESConfig(history_max_length=50))
        collator = getattr(model, method)(lares_data)
        assert isinstance(collator, cls)
        assert model._num_items == 8


# ---- LARESTrainer (SL + Recurrence Scaling + RL/GRPO) ----


@pytest.mark.parametrize("reward_metric", ["recall", "ndcg"])
def test_lares_compute_advantages_and_interleave_pad(reward_metric: str) -> None:
    # 2 samples x group_num=2 -> BG=4, vocab N=5.
    # Sample 0: rollout 0 hits target 2 at rank 1, rollout 1 misses -> opposite-sign advantages.
    logps = torch.tensor(
        [
            [-5.0, -4.0, -0.1, -3.0, -2.0],
            [-0.1, -0.2, -5.0, -3.0, -4.0],
            [-5.0, -0.1, -4.0, -3.0, -2.0],
            [-5.0, -0.1, -4.0, -3.0, -2.0],
        ]
    )
    pos_items = torch.tensor([2, 2, 1, 1], dtype=torch.long)
    adv, total_reward = _compute_advantages(logps, pos_items, k=2, group_num=2, reward_metric=reward_metric)
    assert adv.shape == (4,) and torch.isfinite(adv).all()
    assert adv[0].item() > 0.0 and adv[1].item() < 0.0
    assert adv[2].item() == pytest.approx(0.0, abs=1e-4)
    assert total_reward == pytest.approx(3.0)

    with pytest.raises(ValueError, match="Unsupported reward_metric"):
        _compute_advantages(logps, pos_items, k=2, group_num=2, reward_metric="bogus")

    # _interleave_and_pad pads variable-length recurrence rollouts [T_g, B, N] -> [B*G, T_max, N].
    r1 = torch.ones((2, 2, 4))
    r2 = torch.full((3, 2, 4), 2.0)
    interleaved = _interleave_and_pad([r1, r2])
    assert interleaved.shape == (4, 3, 4)


def test_lares_trainer_sl_recurrence_scaling_and_rl_grpo_smoke(tmp_path: Path) -> None:
    eval_cfg = EvalConfig(protocol="full", metrics=(MetricSpec(name="recall", ks=(3,)),), exclude_history=True)
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=eval_cfg)
    sl_cfg = LARESConfig(
        history_max_length=10,
        hidden_size=16,
        n_pre_layers=1,
        n_core_layers=1,
        n_heads=2,
        inner_size=32,
        hidden_dropout_prob=0.0,
        attn_dropout_prob=0.0,
        mean_recurrence=2.0,
        test_recurrence_ratios=(0.5, 1.0),
        stage="SL",
    )
    lares_data = LARESModelDataset.from_task_dataset(prepared, model_config=sl_cfg)
    sl_model = LARESModel(sl_cfg)
    trainer_cfg = TrainerConfig(
        batch_size=2,
        shuffle=False,
        max_epochs=1,
        monitor="recall@3",
        optimizer=OptimizerConfig(name="SGD", kwargs={"lr": 1e-2}),
        checkpoint=CheckpointConfig(save_best=True, save_last=True),
        eval=eval_cfg,
    )

    sl_res = LARESTrainer(trainer_cfg).run(sl_model, lares_data, output_dir=tmp_path / "sl")
    assert set(sl_res["test_scaling"]) == {"1", "2"}
    assert "recall@3" in sl_res["test"]
    assert sl_model._eval_recurrence_override is None
    best_ckpt = Path(sl_res["fit"]["checkpoint_paths"]["best"])
    assert best_ckpt.exists()

    # Unknown stage & missing pretrained path guards.
    bad_stage_model = LARESModel(LARESConfig(stage="INVALID"))
    with pytest.raises(ValueError, match="Unknown training stage"):
        LARESTrainer(trainer_cfg).run(bad_stage_model, lares_data, output_dir=tmp_path / "bad_stage")

    rl_missing = LARESModel(LARESConfig(stage="RL", pretrain_model_path=""))
    with pytest.raises(ValueError, match="pretrain_model_path"):
        LARESTrainer(trainer_cfg).run(rl_missing, lares_data, output_dir=tmp_path / "rl_missing")

    # 1-epoch RL (GRPO) smoke loading the SL checkpoint.
    rl_cfg = LARESConfig(
        history_max_length=10,
        hidden_size=16,
        n_pre_layers=1,
        n_core_layers=1,
        n_heads=2,
        inner_size=32,
        hidden_dropout_prob=0.0,
        attn_dropout_prob=0.0,
        mean_recurrence=2.0,
        test_recurrence_ratios=(1.0,),
        stage="RL",
        pretrain_model_path=str(best_ckpt),
        group_num=2,
        k=3,
        beta=0.01,
        reward_metric="ndcg",
    )
    rl_model = LARESModel(rl_cfg)
    rl_model.ensure_initialized(lares_data)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        rl_res = LARESTrainer(trainer_cfg).run(rl_model, lares_data, output_dir=tmp_path / "rl")
    assert len(rl_res["fit"]["train_history"]) == 1
    assert "reward" in rl_res["fit"]["train_history"][0]
    assert "recall@3" in rl_res["test"]
