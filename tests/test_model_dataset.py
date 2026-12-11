from __future__ import annotations

from typing import Any

import pytest

from recbole3.dataset import FrameDataset
from recbole3.model import BaseModelDataset, ModelConfig, ModelDatasets
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


@pytest.fixture
def prepared_stub() -> StubDataset:
    return StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())


class PartialUpdateModelDataset(BaseModelDataset[Any, Any]):
    def _build_model_datasets(self, *, model_config: ModelConfig) -> ModelDatasets[Any, Any]:
        train_frame = self.get_train_dataset().frame.iloc[:-1].copy()
        valid_frame = self.get_eval_dataset("valid").frame.iloc[:1].copy()
        test_frame = self.get_eval_dataset("test").frame.iloc[:1].copy()
        if model_config.name == "train_only":
            return ModelDatasets(train_dataset=FrameDataset(train_frame))
        return ModelDatasets(valid_dataset=FrameDataset(valid_frame), test_dataset=FrameDataset(test_frame))


class MetadataOnlyModelDataset(BaseModelDataset[Any, Any]):
    def _build_model_datasets(self, *, model_config: ModelConfig) -> ModelDatasets[Any, Any]:
        self.model_name = model_config.name
        return ModelDatasets()


class LegacyStyleModelDataset(BaseModelDataset[Any, Any]):
    def _build_model_datasets(self, *, model_config: ModelConfig) -> ModelDatasets[Any, Any]:
        return None  # type: ignore[return-value]


class InvalidReturnModelDataset(BaseModelDataset[Any, Any]):
    def _build_model_datasets(self, *, model_config: ModelConfig) -> ModelDatasets[Any, Any]:
        return "invalid"  # type: ignore[return-value]


class InvalidTrainDatasetModelDataset(BaseModelDataset[Any, Any]):
    def _build_model_datasets(self, *, model_config: ModelConfig) -> ModelDatasets[Any, Any]:
        return ModelDatasets(train_dataset=[1, 2, 3])  # type: ignore[arg-type]


def test_model_dataset_partial_and_eval_updates_preserve_unmodified_splits(prepared_stub: StubDataset) -> None:
    train_updated = PartialUpdateModelDataset.from_task_dataset(prepared_stub, model_config=ModelConfig(name="train_only"))
    assert len(train_updated.get_train_dataset()) == len(prepared_stub.get_train_dataset()) - 1
    assert train_updated.get_eval_dataset("valid") is prepared_stub.get_eval_dataset("valid")
    assert train_updated.get_eval_dataset("test") is prepared_stub.get_eval_dataset("test")

    eval_updated = PartialUpdateModelDataset.from_task_dataset(prepared_stub, model_config=ModelConfig(name="eval_only"))
    assert eval_updated.get_train_dataset() is prepared_stub.get_train_dataset()
    assert len(eval_updated.get_eval_dataset("valid")) == 1
    assert len(eval_updated.get_eval_dataset("test")) == 1


def test_model_dataset_empty_update_preserves_splits_and_isolates_tables(prepared_stub: StubDataset) -> None:
    model_data = MetadataOnlyModelDataset.from_task_dataset(prepared_stub, model_config=ModelConfig(name="metadata_only"))

    assert model_data.model_name == "metadata_only"
    assert model_data.get_train_dataset() is prepared_stub.get_train_dataset()
    assert model_data.get_eval_dataset("valid") is prepared_stub.get_eval_dataset("valid")
    assert model_data.get_eval_dataset("test") is prepared_stub.get_eval_dataset("test")

    # Mutating cloned model_data internal tables must not leak back into the source task dataset.
    model_data._item_table["extra_col"] = 1
    assert "extra_col" not in prepared_stub.get_item_table().columns


def test_model_dataset_rejects_unprepared_non_dataset_and_invalid_returns(prepared_stub: StubDataset) -> None:
    with pytest.raises(TypeError, match="prepared BaseTaskDataset"):
        MetadataOnlyModelDataset.from_task_dataset("not_a_dataset", model_config=ModelConfig(name="x"))  # type: ignore[arg-type]

    unprepared = StubDataset(StubDatasetConfig())
    with pytest.raises(RuntimeError, match="must be prepared"):
        MetadataOnlyModelDataset.from_task_dataset(unprepared, model_config=ModelConfig(name="x"))

    with pytest.raises(TypeError, match="must return ModelDatasets"):
        LegacyStyleModelDataset.from_task_dataset(prepared_stub, model_config=ModelConfig(name="legacy"))

    with pytest.raises(TypeError, match="got str"):
        InvalidReturnModelDataset.from_task_dataset(prepared_stub, model_config=ModelConfig(name="invalid"))

    with pytest.raises(TypeError, match="ModelDatasets.train_dataset"):
        InvalidTrainDatasetModelDataset.from_task_dataset(prepared_stub, model_config=ModelConfig(name="invalid_split"))
