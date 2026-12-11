from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
import torch

from recbole3.dataset import ITEM_ID, LABEL, USER_ID
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import (
    RANKMIXER_FEATURES,
    RankMixerConfig,
    RankMixerEvalCollator,
    RankMixerModel,
    RankMixerTrainCollator,
    get_model_spec,
)
from recbole3.model.rankmixer.data import (
    RankMixerPreparedData,
    build_rankmixer_feature_columns,
    resolve_rankmixer_feature_columns,
)
from recbole3.trainer import OptimizerConfig, Trainer, TrainerConfig


def _make_rankmixer_frame(num_rows: int = 4, num_features: int = 4, hash_size: int = 16) -> pd.DataFrame:
    rows = []
    for i in range(num_rows):
        row: dict[str, object] = {USER_ID: i % 2, ITEM_ID: i, LABEL: float(i % 2)}
        for f in range(num_features):
            row[f"feature_{f}"] = (i * 3 + f) % hash_size
        rows.append(row)
    return pd.DataFrame(rows)


def _make_prepared(num_features: int = 4, hash_size: int = 16) -> RankMixerPreparedData:
    @dataclass
    class _Cfg:
        name: str = "synthetic_ctr"
        hash_size: int = 16

    return RankMixerPreparedData(
        config=_Cfg(hash_size=hash_size),
        train_frame=_make_rankmixer_frame(6, num_features, hash_size),
        valid_frame=_make_rankmixer_frame(4, num_features, hash_size),
        test_frame=_make_rankmixer_frame(4, num_features, hash_size),
    )


def test_rankmixer_registration_feature_columns_and_collators() -> None:
    spec = get_model_spec("rankmixer")
    assert (spec.config_cls, spec.model_cls) == (RankMixerConfig, RankMixerModel)

    assert build_rankmixer_feature_columns(3) == ("feature_0", "feature_1", "feature_2")
    with pytest.raises(ValueError, match="positive integer"):
        build_rankmixer_feature_columns(0)

    explicit = RankMixerConfig(num_features=2, feature_columns=("f_a", "f_b"))
    assert resolve_rankmixer_feature_columns(explicit) == ("f_a", "f_b")
    with pytest.raises(ValueError, match="length must match"):
        resolve_rankmixer_feature_columns(RankMixerConfig(num_features=3, feature_columns=("f_a",)))

    prepared = _make_prepared(num_features=4, hash_size=16)
    cfg = RankMixerConfig(num_features=4, hash_size=16)
    train_batch = RankMixerTrainCollator(cfg, prepared)(prepared.train_frame)
    eval_batch = RankMixerEvalCollator(cfg, prepared)(prepared.valid_frame)

    assert train_batch[RANKMIXER_FEATURES].shape == (6, 4)
    assert train_batch[LABEL].dtype == torch.float32
    assert eval_batch[RANKMIXER_FEATURES].shape == (4, 4)
    assert LABEL not in eval_batch

    with pytest.raises(ValueError, match="missing"):
        RankMixerEvalCollator(cfg, prepared)(prepared.valid_frame.drop(columns=["feature_3"]))


def test_rankmixer_layers_forward_loss_backward_predict_and_guards() -> None:
    from recbole3.model.rankmixer.model import PerTokenFFN, TokenMix

    for use_add_norm in (True, False):
        tm = TokenMix(num_features=4, dim_multiplier=2, num_heads=2, use_add_norm=use_add_norm)
        x = torch.randn(3, 4 * 8)
        assert tm(x).shape == (3, 4 * 8)

    with pytest.raises(ValueError, match="divisible"):
        TokenMix(num_features=4, dim_multiplier=2, num_heads=3, use_add_norm=True)

    ffn = PerTokenFFN(num_features=4, dim_multiplier=2, ffn_multiplier=2)
    assert ffn(torch.randn(3, 4 * 8)).shape == (3, 4 * 8)

    prepared = _make_prepared(num_features=4, hash_size=16)
    bad_hash_model = RankMixerModel(RankMixerConfig(num_features=4, hash_size=32, embedding_dim=4, num_layers=1, mix_hidden_dims=(8,)))
    with pytest.raises(ValueError, match="does not match dataset hash_size"):
        bad_hash_model.build_train_collator(prepared)

    cfg = RankMixerConfig(
        num_features=4,
        hash_size=16,
        embedding_dim=4,
        dim_multiplier=2,
        num_layers=1,
        num_heads=2,
        ffn_multiplier=2,
        mix_hidden_dims=(8,),
        dropout=0.0,
    )
    model = RankMixerModel(cfg)
    batch = model.build_train_collator(prepared)(prepared.train_frame)
    outputs = model.forward(batch)
    loss = model.compute_loss(batch, outputs)
    assert outputs["logits"].shape == (6,)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)

    model.eval()
    eval_batch = model.build_eval_collator(prepared)(prepared.test_frame)
    with torch.no_grad():
        probs = model.predict(eval_batch)
    assert probs.shape == (4,)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    with pytest.raises(ValueError, match="expects features with shape"):
        model.forward({RANKMIXER_FEATURES: torch.zeros((2, 3), dtype=torch.long)})


def test_rankmixer_labeled_trainer_cpu_smoke(tmp_path: Path) -> None:
    prepared = _make_prepared(num_features=4, hash_size=16)
    cfg = RankMixerConfig(
        num_features=4,
        hash_size=16,
        embedding_dim=4,
        dim_multiplier=2,
        num_layers=1,
        num_heads=2,
        ffn_multiplier=2,
        mix_hidden_dims=(8,),
        dropout=0.0,
    )
    model = RankMixerModel(cfg)
    trainer = Trainer(
        TrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=1,
            optimizer=OptimizerConfig(name="Adam", kwargs={"lr": 1e-3}),
            eval=EvalConfig(protocol="labeled", metrics=(MetricSpec(name="auc"), MetricSpec(name="logloss"))),
        )
    )

    result = trainer.run(model, prepared, output_dir=tmp_path)
    assert len(result["fit"]["train_history"]) == 1
    assert "auc" in result["test"]["metrics"] and "logloss" in result["test"]["metrics"]
