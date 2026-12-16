from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from recbole3.dataset import FrameDataset, ITEM_ID
from recbole3.model.base import BaseCollator, ModelConfig, ModelDatasets
from recbole3.model.lsrm.config import LSRMConfig
from recbole3.model.sequential import BaseSequentialModelDataset, HISTORY_ITEM_IDS

ITEM_ID_OFFSET = 1
PAD_TOKEN = 0
LABEL_IGNORE = -100


class LSRMModelDataset(BaseSequentialModelDataset):
    """Model-side dataset that adds history_item_ids for LSRM, filtering out empty-history records."""

    def _build_model_datasets(self, *, model_config: ModelConfig) -> ModelDatasets:
        model_datasets = super()._build_model_datasets(model_config=model_config)
        train_frame = _filter_empty(_dataset_frame(model_datasets.train_dataset))
        valid_frame = _filter_empty(_dataset_frame(model_datasets.valid_dataset))
        test_frame = _filter_empty(_dataset_frame(model_datasets.test_dataset))
        return ModelDatasets(
            train_dataset=FrameDataset(train_frame),
            valid_dataset=FrameDataset(valid_frame),
            test_dataset=FrameDataset(test_frame),
        )


def _filter_empty(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame[HISTORY_ITEM_IDS].apply(len) > 0].reset_index(drop=True)


def _dataset_frame(dataset: Dataset[Any]) -> pd.DataFrame:
    if not isinstance(dataset, FrameDataset):
        raise TypeError(f"LSRM requires FrameDataset, got {type(dataset).__name__}.")
    return dataset.frame.copy()


class _LSRMBaseCollator(BaseCollator):
    config: LSRMConfig

    def __init__(self, config: LSRMConfig, prepared_data: Any):
        super().__init__(config, prepared_data)
        self.history_max_length = int(config.history_max_length)

    def _extract_histories_and_targets(
        self,
        feature_records: pd.DataFrame | Sequence[Mapping[str, Any]],
        *,
        include_targets: bool,
    ) -> tuple[list[Sequence[int]], list[int] | None]:
        if isinstance(feature_records, pd.DataFrame):
            histories = (
                [() if h is None else h for h in feature_records[HISTORY_ITEM_IDS].tolist()]
                if len(feature_records)
                else []
            )
            targets = (
                feature_records[ITEM_ID].tolist()
                if (include_targets and len(feature_records))
                else ([] if include_targets else None)
            )
            return histories, targets
        rows = list(feature_records)
        histories = [() if record.get(HISTORY_ITEM_IDS) is None else record[HISTORY_ITEM_IDS] for record in rows]
        targets = [int(record[ITEM_ID]) for record in rows] if include_targets else None
        return histories, targets


class LSRMTrainCollator(_LSRMBaseCollator):
    """Collate LSRM training records into next-token prediction batches."""

    def __call__(self, feature_records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        raw_histories, raw_targets = self._extract_histories_and_targets(feature_records, include_targets=True)
        assert raw_targets is not None
        batch_size = len(raw_histories)
        max_hist = self.history_max_length

        trimmed: list[Sequence[int]] = []
        max_len = 0
        for history in raw_histories:
            seq = history[-max_hist:] if len(history) > max_hist else history
            trimmed.append(seq)
            if len(seq) > max_len:
                max_len = len(seq)

        input_ids = np.full((batch_size, max_len), PAD_TOKEN, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        labels = np.full((batch_size, max_len), LABEL_IGNORE, dtype=np.int64)
        history_lengths = np.empty(batch_size, dtype=np.int64)

        for row_idx, (seq, target_item_id) in enumerate(zip(trimmed, raw_targets)):
            seq_len = len(seq)
            history_lengths[row_idx] = seq_len
            if seq_len > 0:
                input_ids[row_idx, :seq_len] = seq
                input_ids[row_idx, :seq_len] += ITEM_ID_OFFSET
                attention_mask[row_idx, :seq_len] = 1
                # Only compute loss at the last position (target item)
                labels[row_idx, seq_len - 1] = int(target_item_id) + ITEM_ID_OFFSET

        return {
            "input_ids": torch.from_numpy(input_ids),
            "attention_mask": torch.from_numpy(attention_mask),
            "labels": torch.from_numpy(labels),
            "history_lengths": torch.from_numpy(history_lengths),
        }


class LSRMEvalCollator(_LSRMBaseCollator):
    """Collate LSRM evaluation records into padded history tensors."""

    def __call__(self, feature_records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        raw_histories, _ = self._extract_histories_and_targets(feature_records, include_targets=False)
        batch_size = len(raw_histories)
        max_hist = self.history_max_length

        trimmed: list[Sequence[int]] = []
        max_len = 0
        for history in raw_histories:
            seq = history[-max_hist:] if len(history) > max_hist else history
            trimmed.append(seq)
            if len(seq) > max_len:
                max_len = len(seq)

        input_ids = np.full((batch_size, max_len), PAD_TOKEN, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        history_lengths = np.empty(batch_size, dtype=np.int64)

        for row_idx, seq in enumerate(trimmed):
            seq_len = len(seq)
            history_lengths[row_idx] = seq_len
            if seq_len > 0:
                input_ids[row_idx, :seq_len] = seq
                input_ids[row_idx, :seq_len] += ITEM_ID_OFFSET
                attention_mask[row_idx, :seq_len] = 1

        return {
            "input_ids": torch.from_numpy(input_ids),
            "attention_mask": torch.from_numpy(attention_mask),
            "history_lengths": torch.from_numpy(history_lengths),
        }


__all__ = [
    "LSRMModelDataset",
    "LSRMTrainCollator",
    "LSRMEvalCollator",
]
