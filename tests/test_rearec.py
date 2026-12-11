from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from torch import nn

from recbole3.dataset import ITEM_ID, TIMESTAMP, USER_ID
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import (
    HISTORY_ITEM_IDS,
    HISTORY_TIMESTAMPS,
    MODEL_TABLE,
    ReaRecConfig,
    ReaRecModel,
    ReaRecModelDataset,
    ReaRecTrainer,
    get_model_spec,
)
from recbole3.model.hstu.config import HSTU_PADDING_ITEM_ID, ITEM_ID_OFFSET
from recbole3.model.hstu.model import HSTUModel
from recbole3.model.rearec.data import (
    ReaRecEvalCollator,
    ReaRecHSTUEvalCollator,
    ReaRecHSTUTrainCollator,
    ReaRecTrainCollator,
)
from recbole3.model.rearec.layers import (
    HSTUBackbone,
    ReaRecAutoRegressiveWrapper,
    SASRecBackbone,
    TransformerEncoder,
    build_causal_attention_mask,
)
from recbole3.model.sequential import SequentialModelConfig
from recbole3.trainer import OptimizerConfig, TrainerConfig
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


_NUM_ITEMS = 50
_B = 4
_L = 8
_D = 16
_K = 2


def _sasrec_config(**kwargs: Any) -> ReaRecConfig:
    defaults: dict[str, Any] = dict(
        name="rearec",
        backbone="sasrec",
        history_max_length=_L,
        embedding_dim=_D,
        num_layers=1,
        num_heads=2,
        inner_size=32,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        dropout=0.0,
        initializer_range=0.02,
        learning_strategy="prl",
        reason_step=_K,
        temperature=0.07,
        kl_weight=0.05,
        pl_weight=1.0,
        temp_scale=5.0,
        noise_factor=0.01,
        cl_weight=1.0,
        warmup_epochs=0,
    )
    defaults.update(kwargs)
    return ReaRecConfig(**defaults)


def _hstu_config(**kwargs: Any) -> ReaRecConfig:
    defaults: dict[str, Any] = dict(
        name="rearec",
        backbone="hstu",
        history_max_length=_L,
        embedding_dim=_D,
        num_layers=1,
        num_heads=2,
        reason_step=_K,
        temperature=0.07,
        attention_dim=8,
        linear_hidden_dim=8,
        num_time_buckets=16,
    )
    defaults.update(kwargs)
    return ReaRecConfig(**defaults)


def _make_sasrec_batch() -> dict[str, torch.Tensor]:
    lengths = torch.randint(1, _L + 1, (_B,))
    history = torch.full((_B, _L), _NUM_ITEMS, dtype=torch.long)
    for i, ln in enumerate(lengths.tolist()):
        history[i, _L - int(ln) :] = torch.randint(0, _NUM_ITEMS, (int(ln),))
    return {
        HISTORY_ITEM_IDS: history,
        "history_lengths": lengths,
        ITEM_ID: torch.randint(0, _NUM_ITEMS, (_B,)),
    }


def _make_encoder() -> TransformerEncoder:
    return TransformerEncoder(
        n_layers=1,
        n_heads=2,
        hidden_size=_D,
        inner_size=32,
        hidden_dropout_prob=0.0,
        attn_dropout_prob=0.0,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
    )


# ---------------------------------------------------------------------------
# Config & registration
# ---------------------------------------------------------------------------


def test_rearec_config_defaults_and_registration() -> None:
    cfg = ReaRecConfig()
    assert isinstance(cfg, SequentialModelConfig)
    assert (cfg.name, cfg.backbone, cfg.learning_strategy, cfg.reason_step) == ("rearec", "sasrec", "prl", 2)
    assert (cfg.embedding_dim, cfg.warmup_epochs, cfg.normalize_embeddings) == (256, 0, True)
    assert (cfg.attention_dim, cfg.linear_hidden_dim, cfg.num_time_buckets) == (32, 32, 128)

    assert "rearec" in MODEL_TABLE
    spec = get_model_spec("rearec")
    assert (spec.model_cls, spec.config_cls, spec.model_data_cls, spec.trainer_cls, spec.trainer_config_cls) == (
        ReaRecModel,
        ReaRecConfig,
        ReaRecModelDataset,
        ReaRecTrainer,
        TrainerConfig,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA to test cross-device handling")
def test_rearec_handles_cpu_batch_with_cuda_model() -> None:
    model = ReaRecModel(_sasrec_config())
    model._init_params(_NUM_ITEMS)
    model.cuda()

    batch = _make_sasrec_batch()
    assert batch[HISTORY_ITEM_IDS].device.type == "cpu"

    model.train()
    loss = model.compute_loss(batch, model.forward(batch))
    assert loss.ndim == 0 and torch.isfinite(loss)

    model.eval()
    with torch.no_grad():
        assert model.predict(batch, k=5).shape == (_B, 5)


# ---------------------------------------------------------------------------
# ReaRecModelDataset & Collators
# ---------------------------------------------------------------------------


def test_rearec_model_dataset_sasrec_and_hstu_histories() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())

    sasrec_frame = ReaRecModelDataset.from_task_dataset(
        prepared, model_config=ReaRecConfig(backbone="sasrec", history_max_length=2)
    ).get_train_dataset().frame
    assert HISTORY_ITEM_IDS in sasrec_frame.columns and HISTORY_TIMESTAMPS not in sasrec_frame.columns
    rows = sasrec_frame[[USER_ID, ITEM_ID, HISTORY_ITEM_IDS]].to_dict("records")
    assert rows[0][HISTORY_ITEM_IDS] == () and rows[1][HISTORY_ITEM_IDS] == (0,)

    hstu_frame = ReaRecModelDataset.from_task_dataset(
        prepared, model_config=ReaRecConfig(backbone="hstu", history_max_length=10)
    ).get_train_dataset().frame
    assert HISTORY_ITEM_IDS in hstu_frame.columns and HISTORY_TIMESTAMPS in hstu_frame.columns
    assert len(hstu_frame) == 4
    for uid in (0, 1):
        user_rows = hstu_frame[hstu_frame[USER_ID] == uid].sort_values(TIMESTAMP)
        assert user_rows.iloc[0][HISTORY_ITEM_IDS] == () and user_rows.iloc[0][HISTORY_TIMESTAMPS] == ()
        assert len(user_rows.iloc[1][HISTORY_ITEM_IDS]) == 1 and len(user_rows.iloc[1][HISTORY_TIMESTAMPS]) == 1


def test_rearec_sasrec_collators_pad_truncate_and_exclude_eval_target() -> None:
    train_collator = ReaRecTrainCollator(ReaRecConfig(), object(), num_items=10, history_max_length=4)
    batch = train_collator(
        pd.DataFrame(
            [
                {HISTORY_ITEM_IDS: (0, 1, 2), ITEM_ID: 3},
                {HISTORY_ITEM_IDS: (4,), ITEM_ID: 5},
            ]
        )
    )
    assert batch[HISTORY_ITEM_IDS].tolist() == [[10, 0, 1, 2], [10, 10, 10, 4]]
    assert batch["history_lengths"].tolist() == [3, 1]
    assert batch[ITEM_ID].tolist() == [3, 5]

    trunc = ReaRecTrainCollator(ReaRecConfig(), object(), num_items=20, history_max_length=2)(
        pd.DataFrame([{HISTORY_ITEM_IDS: (0, 1, 2, 3, 4), ITEM_ID: 5}])
    )
    assert trunc[HISTORY_ITEM_IDS][0].tolist() == [3, 4] and trunc["history_lengths"].tolist() == [2]

    eval_batch = ReaRecEvalCollator(ReaRecConfig(), object(), num_items=10, history_max_length=3)(
        pd.DataFrame([{HISTORY_ITEM_IDS: (1, 2), ITEM_ID: 9}])
    )
    assert ITEM_ID not in eval_batch and eval_batch[HISTORY_ITEM_IDS][0].tolist() == [10, 1, 2]


def test_rearec_hstu_collators_right_pad_query_slot_without_target_leak() -> None:
    train_batch = ReaRecHSTUTrainCollator(ReaRecConfig(), object(), history_max_length=4)(
        pd.DataFrame(
            [
                {HISTORY_ITEM_IDS: (0, 1, 2), HISTORY_TIMESTAMPS: (1.0, 2.0, 3.0), ITEM_ID: 99, TIMESTAMP: 10.0},
                {HISTORY_ITEM_IDS: (4,), HISTORY_TIMESTAMPS: (5.0,), ITEM_ID: 6, TIMESTAMP: 20.0},
            ]
        )
    )
    assert train_batch[HISTORY_ITEM_IDS].tolist() == [
        [0, 1, 2, HSTU_PADDING_ITEM_ID, HSTU_PADDING_ITEM_ID],
        [4, HSTU_PADDING_ITEM_ID, HSTU_PADDING_ITEM_ID, HSTU_PADDING_ITEM_ID, HSTU_PADDING_ITEM_ID],
    ]
    assert 99 not in train_batch[HISTORY_ITEM_IDS][0].tolist()
    assert train_batch["history_lengths"].tolist() == [3, 1]
    assert train_batch[ITEM_ID].tolist() == [99, 6]
    assert train_batch[HISTORY_TIMESTAMPS][1].tolist() == pytest.approx([5.0, 20.0, 0.0, 0.0, 0.0])

    eval_batch = ReaRecHSTUEvalCollator(ReaRecConfig(), object(), history_max_length=3)(
        pd.DataFrame([{HISTORY_ITEM_IDS: (1, 2), HISTORY_TIMESTAMPS: (2.0, 3.0), ITEM_ID: 9, TIMESTAMP: 99.0}])
    )
    assert ITEM_ID not in eval_batch
    assert eval_batch[HISTORY_ITEM_IDS][0].tolist() == [1, 2, HSTU_PADDING_ITEM_ID, HSTU_PADDING_ITEM_ID]
    assert eval_batch[HISTORY_TIMESTAMPS][0].tolist() == pytest.approx([2.0, 3.0, 99.0, 0.0])


# ---------------------------------------------------------------------------
# Attention mask, KV-cache numerical equivalence, & AR wrapper
# ---------------------------------------------------------------------------


def test_build_causal_attention_mask_padding_causality_and_extension() -> None:
    mask = build_causal_attention_mask(4, torch.tensor([3, 4]), original_seq_len=4)
    assert mask.shape == (2, 1, 4, 4)
    # Row 0 has 1 left-pad column; row 1 is strictly causal.
    assert (mask[0, 0, :, 0] < -1e9).all() and mask[0, 0, 1, 1] == 0.0
    assert mask[1, 0, 0, 1] < -1e9 and mask[1, 0, 0, 2] < -1e9
    assert mask[1, 0, 2, 0] == 0.0 and mask[1, 0, 3, 0] == 0.0

    ext = build_causal_attention_mask(5, torch.tensor([2]), original_seq_len=4)
    assert ext.shape == (1, 1, 5, 5) and ext[0, 0, 4, 4] == 0.0


def test_sasrec_backbone_kv_cache_matches_uncached_full_forward() -> None:
    torch.manual_seed(0)
    enc = _make_encoder().eval()
    backbone = SASRecBackbone(enc)
    seq = torch.randn(_B, _L, _D)
    lengths = torch.tensor([3, 5, 8, 1], dtype=torch.long)
    tok1 = torch.randn(_B, 1, _D)
    tok2 = torch.randn(_B, 1, _D)

    with torch.no_grad():
        h0, state = backbone.initial_encode(seq, lengths, raw_context={"unused": torch.zeros(1)})
        assert h0.shape == (_B, 1, _D) and len(state["kv_caches"]) == 1
        h1, state = backbone.step_encode(tok1, lengths, step=1, original_seq_len=_L, state=state)
        assert state["kv_caches"][0]["k"].shape[2] == _L + 1
        h2, state = backbone.step_encode(tok2, lengths, step=2, original_seq_len=_L, state=state)
        assert state["kv_caches"][0]["k"].shape[2] == _L + 2

        full_seq = torch.cat([seq, tok1, tok2], dim=1)
        full_mask = build_causal_attention_mask(_L + 2, lengths, original_seq_len=_L)
        full_out, _ = enc(full_seq, full_mask, kv_caches=None)

    assert torch.allclose(h0.squeeze(1), full_out[:, _L - 1, :], atol=1e-5)
    assert torch.allclose(h1.squeeze(1), full_out[:, _L, :], atol=1e-5)
    assert torch.allclose(h2.squeeze(1), full_out[:, _L + 1, :], atol=1e-5)


@pytest.mark.parametrize(
    ("reason_step", "training", "noise_factor", "expected_shape"),
    [
        (0, True, 0.0, (_B, 1, _D)),
        (_K, True, 0.0, (_B, _K + 1, _D)),
        (_K, True, 0.1, (2 * _B, _K + 1, _D)),
        (_K, False, 0.1, (_B, _K + 1, _D)),
        (0, True, 0.1, (_B, 1, _D)),
    ],
)
def test_ar_wrapper_shapes_and_batch_doubling(
    reason_step: int,
    training: bool,
    noise_factor: float,
    expected_shape: tuple[int, int, int],
) -> None:
    backbone = SASRecBackbone(_make_encoder())
    wrapper = ReaRecAutoRegressiveWrapper(backbone=backbone, hidden_size=_D, reason_step=reason_step)
    wrapper.train(training)
    out = wrapper(torch.randn(_B, _L, _D), torch.randint(1, _L + 1, (_B,)), noise_factor=noise_factor)
    assert out.shape == expected_shape


def test_ar_wrapper_dropout_decoupling_and_raw_context_doubling(monkeypatch: pytest.MonkeyPatch) -> None:
    for cfg_kwargs, expected_p in [({}, 0.2), ({"dropout": 0.9}, 0.2), ({"wrapper_dropout": 0.35}, 0.35)]:
        model = ReaRecModel(_sasrec_config(**cfg_kwargs))
        model._init_params(_NUM_ITEMS)
        assert model._ar_wrapper.dropout.p == pytest.approx(expected_p)

    backbone = SASRecBackbone(_make_encoder())
    wrapper = ReaRecAutoRegressiveWrapper(backbone=backbone, hidden_size=_D, reason_step=_K)
    wrapper.train()
    captured: dict[str, int] = {}
    orig_initial = backbone.initial_encode

    def spy_initial(s, h, raw_context=None):
        if raw_context is not None:
            captured["batch"] = int(raw_context["item_ids"].shape[0])
        return orig_initial(s, h, raw_context=raw_context)

    monkeypatch.setattr(backbone, "initial_encode", spy_initial)
    wrapper(
        torch.randn(_B, _L, _D),
        torch.randint(1, _L + 1, (_B,)),
        noise_factor=0.1,
        raw_context={"item_ids": torch.zeros(_B, _L, dtype=torch.long)},
    )
    assert captured["batch"] == 2 * _B


# ---------------------------------------------------------------------------
# HSTUBackbone & ReaRecModel init
# ---------------------------------------------------------------------------


def test_hstu_backbone_item_embeddings_and_model_init(monkeypatch: pytest.MonkeyPatch) -> None:
    data = torch.arange((_NUM_ITEMS + 1) * _D, dtype=torch.float32).view(_NUM_ITEMS + 1, _D)

    class _FakeHSTU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._emb = nn.Embedding(_NUM_ITEMS + 1, _D)
            self._emb.weight.data.copy_(data)

        def _item_embedding_module(self) -> nn.Embedding:
            return self._emb

    scoring = HSTUBackbone(_FakeHSTU()).get_item_embs()
    assert scoring.shape == (_NUM_ITEMS, _D) and torch.equal(scoring[0], data[ITEM_ID_OFFSET])

    with pytest.raises(ValueError, match="backbone"):
        ReaRecModel(ReaRecConfig(backbone="unknown"))

    sasrec = ReaRecModel(_sasrec_config())
    sasrec._init_params(_NUM_ITEMS)
    sasrec._init_params(_NUM_ITEMS)  # idempotent
    assert sasrec._model_device() == next(sasrec.parameters()).device
    assert sasrec._item_emb.weight.shape == (_NUM_ITEMS + 1, _D)
    assert sasrec._pos_emb.weight.shape == (_L + 1, _D)
    assert sasrec._scoring_embs().shape == (_NUM_ITEMS, _D)

    monkeypatch.setattr(HSTUModel, "_require_runtime_support", lambda self: None)
    hstu_rearec = ReaRecModel(_hstu_config(normalize_embeddings=False))
    hstu_rearec._init_params(_NUM_ITEMS)
    assert hstu_rearec._item_emb is None and hstu_rearec._pos_emb is None
    assert isinstance(hstu_rearec._ar_wrapper.backbone, HSTUBackbone)
    assert hstu_rearec._ar_wrapper.backbone._hstu.config.history_max_length == _L + max(_K, 1) - 1
    assert hstu_rearec._ar_wrapper.backbone._hstu.config.normalize_embeddings is False
    assert hstu_rearec._scoring_embs().shape == (_NUM_ITEMS, _D)


# ---------------------------------------------------------------------------
# ERL / PRL forward, losses, backward, noise warmup, loss_type, normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected_batch_mult"),
    [
        ({"learning_strategy": "erl", "kl_weight": 0.05}, 1),
        ({"learning_strategy": "erl", "kl_weight": 0.0}, 1),
        ({"learning_strategy": "prl", "noise_factor": 0.1}, 2),
        ({"learning_strategy": "prl", "reason_step": 0}, 1),
        ({"learning_strategy": "erl", "loss_type": "sampled_softmax", "num_negatives": 16, "kl_weight": 0.1}, 1),
        ({"learning_strategy": "prl", "loss_type": "sampled_softmax", "num_negatives": 16, "noise_factor": 0.1}, 2),
    ],
)
def test_rearec_forward_loss_and_backward(kwargs: dict[str, Any], expected_batch_mult: int) -> None:
    model = ReaRecModel(_sasrec_config(**kwargs))
    model._init_params(_NUM_ITEMS)
    model.train()

    batch = _make_sasrec_batch()
    outputs = model.forward(batch)
    expected_steps = kwargs.get("reason_step", _K) + 1
    assert outputs["model_output"].shape == (expected_batch_mult * _B, expected_steps, _D)

    loss = model.compute_loss(batch, outputs)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_rearec_effective_noise_loss_type_and_normalization_rules() -> None:
    # Warmup gates PRL noise; ERL and eval always yield 0.0.
    prl_warm = ReaRecModel(_sasrec_config(learning_strategy="prl", noise_factor=0.1, warmup_epochs=3))
    prl_warm._init_params(_NUM_ITEMS)
    prl_warm.train()
    prl_warm._steps_per_epoch = 10
    prl_warm._train_steps = 25
    assert prl_warm._effective_noise_factor() == 0.0
    prl_warm._train_steps = 31
    assert prl_warm._effective_noise_factor() > 0.0

    prl_nowarm = ReaRecModel(_sasrec_config(learning_strategy="prl", noise_factor=0.1, warmup_epochs=0))
    prl_nowarm._init_params(_NUM_ITEMS)
    prl_nowarm.train()
    assert prl_nowarm._effective_noise_factor() == pytest.approx(0.1)
    prl_nowarm.eval()
    assert prl_nowarm._effective_noise_factor() == 0.0

    erl = ReaRecModel(_sasrec_config(learning_strategy="erl", noise_factor=0.1))
    erl._init_params(_NUM_ITEMS)
    erl.train()
    assert erl._effective_noise_factor() == 0.0

    # Loss type resolution
    assert ReaRecModel(_sasrec_config(backbone="sasrec", loss_type="auto"))._effective_loss_type() == "ce"
    assert ReaRecModel(_hstu_config(loss_type="auto"))._effective_loss_type() == "sampled_softmax"
    assert ReaRecModel(_sasrec_config(backbone="sasrec", loss_type="sampled_softmax"))._effective_loss_type() == "sampled_softmax"
    assert ReaRecModel(_hstu_config(loss_type="ce"))._effective_loss_type() == "ce"
    with pytest.raises(ValueError, match="loss_type"):
        ReaRecModel(_sasrec_config(loss_type="unknown"))._effective_loss_type()

    # Normalization: ignored for SASRec, respected for HSTU.
    assert ReaRecModel(_sasrec_config(normalize_embeddings=True))._should_normalize() is False
    assert ReaRecModel(_hstu_config(normalize_embeddings=True))._should_normalize() is True
    assert ReaRecModel(_hstu_config(normalize_embeddings=False))._should_normalize() is False

    torch.manual_seed(42)
    m_norm = ReaRecModel(_sasrec_config(normalize_embeddings=True))
    m_norm._init_params(_NUM_ITEMS)
    torch.manual_seed(42)
    m_raw = ReaRecModel(_sasrec_config(normalize_embeddings=False))
    m_raw._init_params(_NUM_ITEMS)
    batch = _make_sasrec_batch()
    torch.manual_seed(0)
    l_norm = m_norm.compute_loss(batch, m_norm.forward(batch))
    torch.manual_seed(0)
    l_raw = m_raw.compute_loss(batch, m_raw.forward(batch))
    assert torch.isclose(l_norm, l_raw)


# ---------------------------------------------------------------------------
# Predict & ReaRecTrainer smoke
# ---------------------------------------------------------------------------


def test_rearec_predict_full_exclusion_and_sampled() -> None:
    model = ReaRecModel(_sasrec_config(learning_strategy="prl", noise_factor=0.1))
    model._init_params(_NUM_ITEMS)
    model.eval()
    batch = _make_sasrec_batch()

    with torch.no_grad():
        assert model.forward(batch)["model_output"].shape == (_B, _K + 1, _D)
        top_k = model.predict(batch, k=10)
        assert top_k.shape == (_B, 10) and top_k.dtype == torch.long

        exclude_ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.long)
        exclude_mask = torch.ones_like(exclude_ids, dtype=torch.bool)
        excl_top = model.predict(batch, k=5, exclude_item_ids=exclude_ids, exclude_mask=exclude_mask)
        for b in range(_B):
            assert set(excl_top[b].tolist()).isdisjoint(set(exclude_ids[b].tolist()))

        candidates = torch.randint(0, _NUM_ITEMS, (_B, 20), dtype=torch.long)
        cand_top = model.predict(batch, k=5, candidate_item_ids=candidates)
        for b in range(_B):
            assert set(cand_top[b].tolist()).issubset(set(candidates[b].tolist()))


def test_rearec_trainer_strips_batch_losses_trims_valid_history_and_invokes_hook(tmp_path: Path) -> None:
    eval_cfg = EvalConfig(protocol="full", exclude_history=True, metrics=(MetricSpec(name="recall", ks=(3,)),))
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=eval_cfg)
    cfg = _sasrec_config(history_max_length=4, reason_step=1, learning_strategy="erl")
    rearec_data = ReaRecModelDataset.from_task_dataset(prepared, model_config=cfg)
    model = ReaRecModel(cfg)
    seen_epochs: list[int] = []
    model.on_epoch_begin = lambda epoch: seen_epochs.append(int(epoch))  # type: ignore[attr-defined]

    trainer = ReaRecTrainer(
        TrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=2,
            monitor="recall@3",
            optimizer=OptimizerConfig(name="Adam", kwargs={"lr": 1e-3}),
            eval=eval_cfg,
        )
    )
    result = trainer.run(model, rearec_data, output_dir=tmp_path)

    assert seen_epochs == [1, 2]
    assert len(result["fit"]["train_history"]) == 2
    assert all("losses" not in entry for entry in result["fit"]["train_history"])
    assert len(result["fit"]["valid_history"]) == 1
    assert "recall@3" in result["test"]["metrics"]
