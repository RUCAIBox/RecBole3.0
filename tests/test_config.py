from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pytest
from omegaconf import OmegaConf

from recbole3.config import instantiate_dataclass
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.trainer import CheckpointConfig, EarlyStoppingConfig, OptimizerConfig, TrainerConfig
from tests.stubs import StubTrainerConfig


def test_trainer_config_defaults_and_required_fields() -> None:
    trainer_config = TrainerConfig(eval=EvalConfig(protocol="labeled"))
    assert trainer_config.optimizer == OptimizerConfig(name="Adam", kwargs={"lr": 1e-3})
    assert trainer_config.scheduler is None

    with pytest.raises(TypeError, match="protocol"):
        EvalConfig()  # type: ignore[call-arg]

    with pytest.raises(TypeError, match="eval"):
        TrainerConfig()  # type: ignore[call-arg]


def test_instantiate_dataclass_recursively_builds_nested_trainer_config_from_dict_and_omegaconf() -> None:
    raw = {
        "batch_size": 2,
        "optimizer": {"name": "AdamW", "kwargs": {"lr": 0.01, "weight_decay": 0.1}},
        "monitor": "recall@5",
        "early_stopping": {"enabled": True, "patience": 2, "min_delta": 0.1},
        "checkpoint": {"save_best": True, "save_last": True},
        "eval": {
            "protocol": "sampled",
            "metrics": [{"name": "recall", "ks": [5, 10]}],
            "neg_sampling_num": 20,
        },
    }

    for source in (raw, OmegaConf.create(raw)):
        trainer_config = instantiate_dataclass(StubTrainerConfig, source)
        assert trainer_config.monitor == "recall@5"
        assert trainer_config.optimizer == OptimizerConfig(name="AdamW", kwargs={"lr": 0.01, "weight_decay": 0.1})
        assert trainer_config.early_stopping == EarlyStoppingConfig(enabled=True, patience=2, min_delta=0.1)
        assert trainer_config.checkpoint == CheckpointConfig(save_best=True, save_last=True)
        assert trainer_config.eval == EvalConfig(
            protocol="sampled",
            metrics=(MetricSpec(name="recall", ks=(5, 10)),),
            neg_sampling_num=20,
        )


@dataclass
class _Inner:
    x: int = 1


@dataclass
class _Outer:
    inner: Optional[_Inner] = None
    pair: tuple[int, str] = (1, "a")
    items: list[_Inner] = field(default_factory=list)


def test_instantiate_dataclass_handles_none_optional_union_and_errors() -> None:
    default_obj = instantiate_dataclass(_Outer, None)
    assert default_obj == _Outer()

    coerced = instantiate_dataclass(
        _Outer,
        {"inner": {"x": 7}, "pair": [2, "b"], "items": [{"x": 3}, {"x": 4}]},
    )
    assert coerced.inner == _Inner(x=7)
    assert coerced.pair == (2, "b")
    assert coerced.items == [_Inner(x=3), _Inner(x=4)]

    with pytest.raises(TypeError, match="not a dataclass type"):
        instantiate_dataclass(dict, {})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unexpected keys"):
        instantiate_dataclass(_Outer, {"unknown_key": 1})

    with pytest.raises(TypeError, match="Expected mapping-like value"):
        instantiate_dataclass(_Outer, {"inner": "not_a_mapping"})
