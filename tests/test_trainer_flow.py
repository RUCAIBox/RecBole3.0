from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest
import torch

from recbole3.dataset import CANDIDATE_ITEM_IDS, ITEM_ID, SEEN_ITEM_IDS
from recbole3.evaluation import EvalConfig, MetricSpec, RankingEvalData, RetrievalEvalData
from recbole3.trainer import CheckpointConfig, EarlyStoppingConfig, OptimizerConfig, SchedulerConfig, Trainer, TrainerConfig
from tests.stubs import (
    StubDataset,
    StubDatasetConfig,
    StubModel,
    StubModelConfig,
    StubRankingDataset,
    StubRankingDatasetConfig,
    StubRankingModel,
    StubRankingModelConfig,
    StubRankingTrainer,
    StubRankingTrainerConfig,
    StubTrainer,
    StubTrainerConfig,
    full_eval_config,
    labeled_eval_config,
    sampled_eval_config,
)


class MissingRetrievalPredictionModel(StubModel):
    def predict(self, model_inputs, *, k: int, candidate_item_ids=None, exclude_item_ids=None, exclude_mask=None):
        raise NotImplementedError("Missing retrieval predict implementation.")


class SpyRetrievalModel(StubModel):
    """Scores smaller item IDs strictly higher so seen-history masking flips top-1 predictions."""

    def __init__(self, config: StubModelConfig):
        super().__init__(config)
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        model_inputs: Mapping[str, Any],
        *,
        k: int,
        candidate_item_ids=None,
        exclude_item_ids=None,
        exclude_mask=None,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "k": k,
                "candidate_item_ids": None if candidate_item_ids is None else candidate_item_ids.detach().cpu().tolist(),
                "exclude_item_ids": None if exclude_item_ids is None else exclude_item_ids.detach().cpu().tolist(),
                "exclude_mask": None if exclude_mask is None else exclude_mask.detach().cpu().tolist(),
            }
        )
        if candidate_item_ids is not None:
            candidate_scores = -candidate_item_ids.float()
            top_indices = torch.topk(candidate_scores, k=k, dim=1).indices
            return torch.gather(candidate_item_ids, 1, top_indices)

        user_ids = model_inputs["user_id"]
        # User 0 target=3, seen=(0,1,2); User 1 target=7, seen=(4,5,6).
        # Score user 0 items as [10, 9, 8, 7, 1, 1, 1, 1] and user 1 items as [1, 1, 1, 1, 10, 9, 8, 7]
        # so unmasked top-1 is a seen item (0 or 4), while masked top-1 is the target (3 or 7).
        per_user_scores = torch.tensor(
            [
                [10.0, 9.0, 8.0, 7.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0, 10.0, 9.0, 8.0, 7.0],
            ],
            device=user_ids.device,
            dtype=torch.float32,
        )
        scores = per_user_scores[user_ids]
        if exclude_item_ids is not None and exclude_mask is not None and exclude_item_ids.numel() > 0:
            history_mask = torch.zeros_like(scores, dtype=torch.bool)
            history_mask.scatter_(1, exclude_item_ids, exclude_mask)
            scores = scores.masked_fill(history_mask, float("-inf"))
        return torch.topk(scores, k=k, dim=1).indices.to(dtype=torch.long)


class TrackingLoadStateDictRankingModel(StubRankingModel):
    def __init__(self, config: StubRankingModelConfig):
        super().__init__(config)
        self.load_state_dict_calls = 0

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True):  # type: ignore[override]
        self.load_state_dict_calls += 1
        return super().load_state_dict(state_dict, strict=strict)


def _mock_eval_result(split: str, metric_name: str, value: float) -> dict[str, Any]:
    return {
        "split": split,
        "protocol": "labeled",
        "loss": None,
        "metrics": {metric_name: value},
        "num_batches": 1,
        "data_stats": {"num_users": 2, "num_items": 8},
    }


def test_train_dataloader_uses_prepared_split_dataset() -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())
    trainer = StubRankingTrainer(StubRankingTrainerConfig(batch_size=2, shuffle=False))
    model = StubRankingModel(StubRankingModelConfig())

    train_dataset = prepared.get_train_dataset()
    train_loader = trainer.build_dataloader(train_dataset, model.build_train_collator(prepared), shuffle=False)
    train_batch = next(iter(train_loader))

    assert len(train_dataset) == 4
    assert train_dataset[0][ITEM_ID] == 0
    assert train_batch["item_id"].tolist() == [0, 1]
    assert "neg_item_id" in train_batch

    valid_method = trainer.create_evaluation_method(prepared)
    valid_loader = trainer.build_dataloader(
        prepared.get_eval_dataset("valid"),
        valid_method.build_eval_collate_fn(model, prepared),
        shuffle=False,
    )
    model_inputs, records = next(iter(valid_loader))
    assert model_inputs["item_id"].tolist() == [2, 6]
    assert records[ITEM_ID].tolist() == [2, 6]
    assert "neg_item_id" not in model_inputs


def test_ranking_method_owns_metric_aggregation() -> None:
    trainer = StubRankingTrainer(StubRankingTrainerConfig())
    result = trainer.create_evaluation_method().compute_metrics(
        [
            RankingEvalData(scores=np.array([0.5]), labels=np.array([1.0]), group_ids=np.array([0])),
            RankingEvalData(scores=np.array([0.5]), labels=np.array([0.0]), group_ids=np.array([1])),
        ]
    )
    assert result["logloss"] == pytest.approx(float(np.log(2.0)))


def test_retrieval_method_owns_metric_aggregation() -> None:
    trainer = StubTrainer(
        StubTrainerConfig(
            eval=EvalConfig(
                protocol="sampled",
                metrics=(MetricSpec(name="recall", ks=(3,)), MetricSpec(name="ndcg", ks=(3,))),
                neg_sampling_num=2,
                candidate_seed=7,
            )
        )
    )
    result = trainer.create_evaluation_method().compute_metrics(
        [
            RetrievalEvalData(pred_item_ids=np.array([[3, 2, 4]]), target_item_ids=np.array([[2]]), target_mask=np.array([[True]])),
            RetrievalEvalData(pred_item_ids=np.array([[5, 4, 1]]), target_item_ids=np.array([[1]]), target_mask=np.array([[True]])),
        ]
    )
    assert result["recall@3"] == pytest.approx(1.0)
    assert result["ndcg@3"] == pytest.approx(0.5 * (1.0 / np.log2(3.0) + 1.0 / np.log2(4.0)))


def test_sampled_evaluation_passes_dataset_candidates_to_predict() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=sampled_eval_config(neg_sampling_num=2, candidate_seed=7))
    expected_candidates = [list(row) for row in prepared.get_eval_dataset("test").frame[CANDIDATE_ITEM_IDS]]
    trainer = StubTrainer(
        StubTrainerConfig(
            batch_size=2,
            shuffle=False,
            eval=EvalConfig(
                protocol="sampled",
                metrics=(MetricSpec(name="recall", ks=(1, 3)), MetricSpec(name="ndcg", ks=(3,))),
                neg_sampling_num=2,
                candidate_seed=7,
            ),
        )
    )
    model = SpyRetrievalModel(StubModelConfig())
    result = trainer.evaluate(model, prepared, split="test")

    assert result["protocol"] == "sampled"
    assert len(model.calls) == 1
    assert model.calls[0]["candidate_item_ids"] == expected_candidates
    assert result["metrics"]["recall@3"] == pytest.approx(1.0)
    # SpyRetrievalModel picks the smallest candidate ID at rank 1; verify recall@1 matches that exact rule.
    targets = prepared.get_eval_dataset("test").frame[ITEM_ID].tolist()
    expected_hits = [int(min(cands) == target) for cands, target in zip(expected_candidates, targets)]
    assert result["metrics"]["recall@1"] == pytest.approx(float(np.mean(expected_hits)))


def test_full_evaluation_seen_history_filtering_toggles_exclude_mask() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    expected_seen = [list(row) for row in prepared.get_eval_dataset("test").frame[SEEN_ITEM_IDS]]

    unfiltered_model = SpyRetrievalModel(StubModelConfig())
    unfiltered_trainer = StubTrainer(
        StubTrainerConfig(
            batch_size=2,
            shuffle=False,
            eval=EvalConfig(protocol="full", metrics=(MetricSpec(name="recall", ks=(1,)),), exclude_history=False),
        )
    )
    unfiltered_res = unfiltered_trainer.evaluate(unfiltered_model, prepared, split="test")
    assert unfiltered_res["metrics"]["recall@1"] == pytest.approx(0.0)
    assert unfiltered_model.calls[0]["exclude_item_ids"] is None

    filtered_model = SpyRetrievalModel(StubModelConfig())
    filtered_trainer = StubTrainer(
        StubTrainerConfig(
            batch_size=2,
            shuffle=False,
            eval=EvalConfig(protocol="full", metrics=(MetricSpec(name="recall", ks=(1,)),), exclude_history=True),
        )
    )
    filtered_res = filtered_trainer.evaluate(filtered_model, prepared, split="test")
    assert filtered_res["protocol"] == "full"
    assert filtered_res["metrics"]["recall@1"] == pytest.approx(1.0)
    assert filtered_model.calls[0]["exclude_item_ids"] == expected_seen
    assert filtered_model.calls[0]["exclude_mask"] == [[True, True, True], [True, True, True]]


def test_fit_respects_eval_steps_and_always_evaluates_final_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())
    trainer = StubRankingTrainer(StubRankingTrainerConfig(batch_size=2, shuffle=False, max_epochs=3, eval_steps=2))
    model = StubRankingModel(StubRankingModelConfig())
    call_count = 0
    original_create_method = trainer.create_evaluation_method

    def counting_create_method(prepared_data):
        nonlocal call_count
        call_count += 1
        return original_create_method(prepared_data)

    monkeypatch.setattr(trainer, "create_evaluation_method", counting_create_method)
    result = trainer.fit(model, prepared)

    assert call_count == 2
    assert [entry["epoch"] for entry in result["valid_history"]] == [2, 3]


def test_fit_stops_early_for_lower_and_higher_is_better_with_min_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())

    # Lower-is-better (logloss)
    trainer_low = StubRankingTrainer(
        StubRankingTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=5,
            monitor="logloss",
            early_stopping=EarlyStoppingConfig(enabled=True, patience=2),
        )
    )
    low_values = iter([1.0, 1.1, 1.2, 1.3, 1.4])
    monkeypatch.setattr(
        trainer_low,
        "_run_evaluation",
        lambda model, prepared_data, *, split, accelerator, model_is_prepared: _mock_eval_result(
            split, "logloss", 0.5 if split == "test" else next(low_values)
        ),
    )
    res_low = trainer_low.fit(StubRankingModel(StubRankingModelConfig()), prepared)
    assert res_low["stopped_early"] is True
    assert res_low["best_epoch"] == 1
    assert len(res_low["train_history"]) == 3

    # Higher-is-better (auc) with min_delta=0.05: gains smaller than 0.05 count as non-improvements.
    trainer_high = StubRankingTrainer(
        StubRankingTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=5,
            eval=EvalConfig(protocol="labeled", metrics=(MetricSpec(name="auc"),)),
            monitor="auc",
            early_stopping=EarlyStoppingConfig(enabled=True, patience=2, min_delta=0.05),
        )
    )
    high_values = iter([0.70, 0.72, 0.74, 0.90, 0.95])
    monkeypatch.setattr(
        trainer_high,
        "_run_evaluation",
        lambda model, prepared_data, *, split, accelerator, model_is_prepared: _mock_eval_result(
            split, "auc", 0.5 if split == "test" else next(high_values)
        ),
    )
    res_high = trainer_high.fit(StubRankingModel(StubRankingModelConfig()), prepared)
    assert res_high["stopped_early"] is True
    assert res_high["best_epoch"] == 1
    assert res_high["best_metric"] == {"name": "auc", "value": 0.70, "higher_is_better": True}


def test_run_loads_best_checkpoint_weights_before_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())
    trainer = StubRankingTrainer(
        StubRankingTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=2,
            monitor="logloss",
            checkpoint=CheckpointConfig(save_best=True),
        )
    )
    model = TrackingLoadStateDictRankingModel(StubRankingModelConfig())
    values = iter([1.0, 1.5])
    scales_per_valid: list[float] = []
    scale_seen_in_test: list[float] = []

    def fake_run_evaluation(eval_model, prepared_data, *, split, accelerator, model_is_prepared):
        current_scale = float(accelerator.unwrap_model(eval_model).scale.detach().item())
        if split == "valid":
            scales_per_valid.append(current_scale)
            return _mock_eval_result(split, "logloss", next(values))
        scale_seen_in_test.append(current_scale)
        return _mock_eval_result(split, "logloss", 0.25)

    monkeypatch.setattr(trainer, "_run_evaluation", fake_run_evaluation)
    result = trainer.run(model, prepared, output_dir=tmp_path)

    assert model.load_state_dict_calls == 1
    assert len(scales_per_valid) == 2
    assert scales_per_valid[0] != scales_per_valid[1]
    assert scale_seen_in_test == [pytest.approx(scales_per_valid[0])]
    assert float(model.scale.detach().item()) == pytest.approx(scales_per_valid[0])
    assert result["test"]["split"] == "test"


def test_trainer_steps_step_epoch_and_plateau_schedulers(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())

    # Step-interval scheduler updates LR across steps.
    step_trainer = StubRankingTrainer(
        StubRankingTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=2,
            optimizer=OptimizerConfig(name="SGD", kwargs={"lr": 0.1}),
            scheduler=SchedulerConfig(name="StepLR", interval="step", kwargs={"step_size": 1, "gamma": 0.5}),
        )
    )
    step_res = step_trainer.fit(StubRankingModel(StubRankingModelConfig()), prepared)
    assert step_res["train_history"][1]["lr"] < step_res["train_history"][0]["lr"]

    # Epoch-interval ReduceLROnPlateau reduces LR when monitor plateaus.
    plateau_trainer = StubRankingTrainer(
        StubRankingTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=3,
            monitor="logloss",
            optimizer=OptimizerConfig(name="SGD", kwargs={"lr": 0.1}),
            scheduler=SchedulerConfig(
                name="ReduceLROnPlateau",
                interval="epoch",
                kwargs={"mode": "min", "factor": 0.5, "patience": 0},
            ),
        )
    )
    plateau_vals = iter([1.0, 1.0, 1.0])
    monkeypatch.setattr(
        plateau_trainer,
        "_run_evaluation",
        lambda model, prepared_data, *, split, accelerator, model_is_prepared: _mock_eval_result(
            split, "logloss", next(plateau_vals)
        ),
    )
    plateau_res = plateau_trainer.fit(StubRankingModel(StubRankingModelConfig()), prepared)
    assert plateau_res["train_history"][2]["lr"] < plateau_res["train_history"][0]["lr"]


def test_save_inference_results_for_retrieval_and_ranking() -> None:
    retrieval_data = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    retrieval_trainer = StubTrainer(
        StubTrainerConfig(
            batch_size=2,
            shuffle=False,
            save_inference_results=True,
            inference_topk=4,
            eval=EvalConfig(protocol="full", metrics=(MetricSpec(name="recall", ks=(2,)),)),
        )
    )
    ret_res = retrieval_trainer.evaluate(StubModel(StubModelConfig()), retrieval_data, split="test")
    assert len(ret_res["inference_results"]["pred_item_ids"]) == 2
    assert all(len(row) == 4 for row in ret_res["inference_results"]["pred_item_ids"])

    ranking_data = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())
    ranking_trainer = StubRankingTrainer(
        StubRankingTrainerConfig(batch_size=2, shuffle=False, save_inference_results=True)
    )
    rank_res = ranking_trainer.evaluate(StubRankingModel(StubRankingModelConfig()), ranking_data, split="test")
    assert len(rank_res["inference_results"]["scores"]) == 2
    assert len(rank_res["inference_results"]["labels"]) == 2

    invalid_topk_trainer = StubRankingTrainer(
        StubRankingTrainerConfig(batch_size=2, shuffle=False, inference_topk=3)
    )
    with pytest.raises(ValueError, match="only supported for retrieval"):
        invalid_topk_trainer.evaluate(StubRankingModel(StubRankingModelConfig()), ranking_data, split="test")


def test_trainer_validation_guards_for_monitor_checkpoints_and_schedulers() -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())
    model = StubRankingModel(StubRankingModelConfig())

    with pytest.raises(ValueError, match="output_dir"):
        StubRankingTrainer(
            StubRankingTrainerConfig(monitor="logloss", checkpoint=CheckpointConfig(save_best=True))
        ).fit(model, prepared, output_dir=None)

    with pytest.raises(ValueError, match="Unknown trainer monitor"):
        StubRankingTrainer(StubRankingTrainerConfig(monitor="does_not_exist")).fit(model, prepared)

    with pytest.raises(ValueError, match="TrainerConfig.monitor is required"):
        StubRankingTrainer(
            StubRankingTrainerConfig(monitor="", early_stopping=EarlyStoppingConfig(enabled=True))
        ).fit(model, prepared)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="interval='epoch'"):
        Trainer(
            TrainerConfig(
                eval=labeled_eval_config(),
                monitor="logloss",
                scheduler=SchedulerConfig(name="ReduceLROnPlateau", interval="step"),
            )
        ).build_scheduler(optimizer, num_training_steps=4, steps_per_epoch=2)

    with pytest.raises(ValueError, match="TrainerConfig.monitor is required"):
        Trainer(
            TrainerConfig(
                eval=labeled_eval_config(),
                monitor="",
                scheduler=SchedulerConfig(name="ReduceLROnPlateau", interval="epoch"),
            )
        ).build_scheduler(optimizer, num_training_steps=4, steps_per_epoch=2)


def test_sampled_evaluation_requires_retrieval_predict_method() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=sampled_eval_config(neg_sampling_num=2, candidate_seed=7))
    trainer = StubTrainer(
        StubTrainerConfig(
            batch_size=2,
            shuffle=False,
            eval=EvalConfig(protocol="sampled", metrics=(MetricSpec(name="recall", ks=(3,)),), neg_sampling_num=2, candidate_seed=7),
        )
    )
    with pytest.raises(NotImplementedError, match="retrieval predict"):
        trainer.evaluate(MissingRetrievalPredictionModel(StubModelConfig()), prepared, split="test")


def test_base_trainer_builds_and_validates_optimizer_and_scheduler() -> None:
    trainer = Trainer(
        TrainerConfig(
            eval=labeled_eval_config(),
            optimizer=OptimizerConfig(name="AdamW", kwargs={"lr": 0.01, "weight_decay": 0.1}),
            scheduler=SchedulerConfig(name="OneCycleLR", kwargs={"max_lr": 0.1}),
            max_epochs=2,
        )
    )
    model = StubRankingModel(StubRankingModelConfig())
    optimizer = trainer.build_optimizer(model)
    scheduler = trainer.build_scheduler(optimizer, num_training_steps=10, steps_per_epoch=5)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    assert scheduler.total_steps == 10

    with pytest.raises(ValueError, match="Unknown torch optimizer"):
        Trainer(
            TrainerConfig(
                eval=labeled_eval_config(),
                optimizer=OptimizerConfig(name="NotAnOptimizer", kwargs={"lr": 0.01}),
            )
        ).build_optimizer(model)

    bad_sched_trainer = Trainer(
        TrainerConfig(
            eval=labeled_eval_config(),
            optimizer=OptimizerConfig(name="SGD", kwargs={"lr": 0.01}),
            scheduler=SchedulerConfig(name="NotAScheduler", kwargs={}),
        )
    )
    with pytest.raises(ValueError, match="Unknown torch scheduler"):
        bad_sched_trainer.build_scheduler(optimizer, num_training_steps=4, steps_per_epoch=2)


def test_create_accelerator_reuses_existing_state_without_conflict() -> None:
    import warnings

    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(reset_partial_state=True)
    try:
        # Simulate an upstream stage (e.g. HF Trainer / GRPO) that already initialized
        # AcceleratorState with bf16 mixed precision.
        initial = Accelerator(mixed_precision="bf16", cpu=True)
        assert initial.mixed_precision == "bf16"

        # Default mixed_precision=None silently inherits the active state.
        default_cfg = TrainerConfig(eval=labeled_eval_config())
        assert default_cfg.mixed_precision is None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reused_default = Trainer(default_cfg).create_accelerator()
        assert isinstance(reused_default, Accelerator)
        assert reused_default.mixed_precision == "bf16"
        assert not [w for w in caught if "AcceleratorState is already initialized" in str(w.message)]

        # Explicitly requesting a different mixed_precision warns and reuses the existing state
        # instead of crashing with ValueError or returning a stub context.
        with pytest.warns(UserWarning, match="AcceleratorState is already initialized"):
            reused_mismatch = Trainer(
                TrainerConfig(mixed_precision="no", eval=labeled_eval_config())
            ).create_accelerator()
        assert isinstance(reused_mismatch, Accelerator)
        assert reused_mismatch.mixed_precision == "bf16"
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)


def test_create_accelerator_respects_env_when_mixed_precision_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(reset_partial_state=True)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "bf16")
    try:
        accelerator = Trainer(TrainerConfig(eval=labeled_eval_config())).create_accelerator()
        assert isinstance(accelerator, Accelerator)
        assert accelerator.mixed_precision == "bf16"
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)
