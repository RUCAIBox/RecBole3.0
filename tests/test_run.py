from __future__ import annotations

import os
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from recbole3 import run as run_module
from recbole3.model import BaseModelDataset, ModelDatasets, get_model_spec
from recbole3.pipeline import Pipeline
from recbole3.run import compose_config, main, run_experiment
from tests.stubs import StubDataset, StubDatasetConfig, StubModelDataset, full_eval_config, write_hydra_stub_configs


def _stub_dataset_yaml(processed_dir: Path) -> str:
    return "\n".join(
        [
            "name: stub_dataset",
            f"processed_dir: {processed_dir.as_posix()}",
            "split:",
            "  strategy: leave_one_out",
            "  order: chronological",
            "  per_user: true",
            "  valid_holdout_num: 1",
            "  test_holdout_num: 1",
        ]
    )


def _stub_model_yaml(model_name: str, *, save_last: bool = False) -> str:
    lines = [
        "# @package _global_",
        "",
        "model:",
        f"  name: {model_name}",
        "trainer:",
        "  batch_size: 2",
        "  shuffle: false",
        "  optimizer:",
        "    name: SGD",
        "    kwargs:",
        "      lr: 0.001",
    ]
    if save_last:
        lines.extend(["  checkpoint:", "    save_last: true"])
    lines.extend(
        [
            "  eval:",
            "    protocol: sampled",
            "    neg_sampling_num: 2",
            "    candidate_seed: 7",
            "    metrics:",
            "      - name: recall",
            "        ks: [3]",
        ]
    )
    return "\n".join(lines)


def test_full_stub_flow_runs(
    tmp_path: Path,
    stub_tables: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = write_hydra_stub_configs(
        tmp_path,
        dataset_name="stub_dataset",
        model_name="stub_model",
        dataset_yaml=_stub_dataset_yaml(tmp_path / "processed"),
        model_yaml=_stub_model_yaml("stub_model", save_last=True),
    )

    result = run_experiment(compose_config(config_dir=config_dir))
    captured_out = capsys.readouterr().out

    assert len(result["prepared_data"].get_train_dataset()) == 4
    assert len(result["prepared_data"].get_eval_dataset("valid")) == 2
    assert len(result["prepared_data"].get_eval_dataset("test")) == 2
    assert result["fit"]["train_history"][0]["num_batches"] == 2
    assert "losses" not in result["fit"]["train_history"][0]
    assert Path(result["fit"]["checkpoint_paths"]["last"]).exists()
    assert result["test"]["protocol"] == "sampled"
    assert "num_epochs: 1" in captured_out
    assert "train_history:" not in captured_out
    assert "valid_history:" not in captured_out
    assert "losses:" not in captured_out


def test_pipeline_serialize_fit_summary_strips_histories_and_keeps_key_metrics() -> None:
    fit_result = {
        "train_history": [
            {"epoch": 1, "loss": 2.5, "num_batches": 10},
            {"epoch": 2, "loss": 1.25, "num_batches": 10},
        ],
        "valid_history": [
            {"epoch": 1, "metrics": {"ndcg@10": 0.2}},
            {"epoch": 2, "metrics": {"ndcg@10": 0.15}},
        ],
        "joint_train_history": [{"epoch": 1, "loss": 2.5}],
        "best_epoch": 1,
        "best_metric": {"name": "ndcg@10", "value": 0.2},
        "stopped_early": False,
        "custom_field": "kept",
    }

    summary = Pipeline.serialize_fit_summary(fit_result)
    assert summary["num_epochs"] == 2
    assert summary["final_train_loss"] == 1.25
    assert summary["best_epoch"] == 1
    assert summary["best_valid_metrics"] == {"ndcg@10": 0.2}
    assert summary["custom_field"] == "kept"
    assert "train_history" not in summary
    assert "valid_history" not in summary
    assert "joint_train_history" not in summary


def test_run_wraps_task_dataset_with_model_data_class(tmp_path: Path, stub_tables: None) -> None:
    config_dir = write_hydra_stub_configs(
        tmp_path,
        dataset_name="stub_dataset",
        model_name="stub_model_with_data",
        dataset_yaml=_stub_dataset_yaml(tmp_path / "processed_model_data"),
        model_yaml=_stub_model_yaml("stub_model_with_data"),
        output_dir=tmp_path / "outputs_model_data",
    )

    result = run_experiment(compose_config(config_dir=config_dir))

    assert isinstance(result["prepared_data"], StubModelDataset)
    assert result["prepared_data"].model_name == "stub_model_with_data"
    assert len(result["prepared_data"].get_train_dataset()) == 4


def test_pipeline_accelerate_runtime_device_sets_restores_and_guards_distributed(
    monkeypatch: pytest.MonkeyPatch,
    stub_tables: None,
) -> None:
    pipeline = Pipeline(cfg=OmegaConf.create({}), model_spec=get_model_spec("stub_model"))

    # auto / None / blank leaves ACCELERATE_TORCH_DEVICE untouched.
    monkeypatch.setenv("ACCELERATE_TORCH_DEVICE", "mps")
    with pipeline._accelerate_runtime_device("auto"):
        assert os.environ["ACCELERATE_TORCH_DEVICE"] == "mps"
    with pipeline._accelerate_runtime_device(None):
        assert os.environ["ACCELERATE_TORCH_DEVICE"] == "mps"

    # Explicit device overrides and restores previous value even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with pipeline._accelerate_runtime_device("CPU"):
            assert os.environ["ACCELERATE_TORCH_DEVICE"] == "cpu"
            raise RuntimeError("boom")
    assert os.environ["ACCELERATE_TORCH_DEVICE"] == "mps"

    # Unset previous value is popped back out on exit.
    monkeypatch.delenv("ACCELERATE_TORCH_DEVICE", raising=False)
    with pipeline._accelerate_runtime_device("cpu"):
        assert os.environ["ACCELERATE_TORCH_DEVICE"] == "cpu"
    assert "ACCELERATE_TORCH_DEVICE" not in os.environ

    # Distributed launch (LOCAL_RANK != -1) rejects explicit runtime.device overrides.
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(ValueError, match="distributed launches"):
        with pipeline._accelerate_runtime_device("cuda:0"):
            pass


def test_pipeline_build_model_data_rejects_invalid_return_and_task_mutation(stub_tables: None) -> None:
    pipeline = Pipeline(cfg=OmegaConf.create({}), model_spec=get_model_spec("stub_model"))
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    model_cfg = OmegaConf.create({"name": "stub_model"})

    class BadReturnModelData:
        @classmethod
        def from_task_dataset(cls, task_dataset, *, model_config):
            return "not_a_dataset"

    with pytest.raises(TypeError, match="must return a BaseTaskDataset"):
        pipeline._build_model_data(prepared, BadReturnModelData, model_cfg)  # type: ignore[arg-type]

    class TaskMutatingModelData(BaseModelDataset):
        def _build_model_datasets(self, *, model_config):
            return ModelDatasets()

        @property
        def task(self):
            return "ranking"

    with pytest.raises(TypeError, match="changed task"):
        pipeline._build_model_data(prepared, TaskMutatingModelData, model_cfg)


def test_pipeline_serialize_prepared_data_and_main_forwards_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    summary = Pipeline.serialize_prepared_data(prepared)
    assert summary == {
        "type": "StubDataset",
        "name": "stub_dataset",
        "num_users": 2,
        "num_items": 8,
        "num_train_records": 4,
        "num_valid_records": 2,
        "num_test_records": 2,
    }

    captured: dict[str, object] = {}
    sentinel_cfg = OmegaConf.create({"model": {"name": "stub_model"}})

    def fake_compose_config(*, overrides=None, config_dir=None):
        captured["overrides"] = list(overrides or [])
        return sentinel_cfg

    def fake_run_experiment(cfg):
        captured["cfg"] = cfg
        return {"ok": True}

    monkeypatch.setattr(run_module, "compose_config", fake_compose_config)
    monkeypatch.setattr(run_module, "run_experiment", fake_run_experiment)

    result = main(["model=sasrec", "runtime.device=cpu"])
    assert result == {"ok": True}
    assert captured["overrides"] == ["model=sasrec", "runtime.device=cpu"]
    assert captured["cfg"] is sentinel_cfg
