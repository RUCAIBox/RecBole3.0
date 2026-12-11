from __future__ import annotations

import pandas as pd
import pytest
from torch.utils.data import Dataset

from recbole3.dataset import ITEM_ID, LABEL, SEEN_ITEM_IDS, TIMESTAMP, USER_ID
from recbole3.model import (
    BaseSequentialModelDataset,
    HISTORY_ITEM_IDS,
    ModelConfig,
    SequentialModelConfig,
    build_history_item_ids,
)
from tests.stubs import (
    StubDataset,
    StubDatasetConfig,
    StubRankingDataset,
    StubRankingDatasetConfig,
    full_eval_config,
    labeled_eval_config,
)


def _rows(dataset, columns: list[str]) -> list[dict]:
    return dataset.frame.loc[:, columns].to_dict("records")


def test_build_history_item_ids_handles_labels_interleaved_users_and_truncation() -> None:
    # Mix positive, non-positive, None (implicit positive), and interleaved users.
    records = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 1, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 10, LABEL: None},
            {USER_ID: 0, ITEM_ID: 2, LABEL: 0.0},
            {USER_ID: 0, ITEM_ID: 3, LABEL: -1.0},
            {USER_ID: 1, ITEM_ID: 11, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 4, LABEL: 1.0},
        ]
    )

    history_item_ids, history_state = build_history_item_ids(records)

    assert history_item_ids == [(), (), (1,), (1,), (10,), (1,)]
    assert history_state == {0: (1, 4), 1: (10, 11)}

    # Truncation keeps only the most recent `history_max_length` items.
    trunc_records = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 4, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 5, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 6, LABEL: 1.0},
        ]
    )
    trunc_histories, trunc_state = build_history_item_ids(
        trunc_records,
        initial_histories={0: (1, 2, 3)},
        history_max_length=2,
    )
    assert trunc_histories == [(2, 3), (3, 4), (4, 5)]
    assert trunc_state == {0: (5, 6)}


@pytest.mark.parametrize("history_max_length", [0, -1])
def test_build_history_item_ids_rejects_non_positive_history_max_length(history_max_length: int) -> None:
    with pytest.raises(ValueError, match="history_max_length"):
        build_history_item_ids(
            pd.DataFrame([{USER_ID: 0, ITEM_ID: 1, LABEL: 1.0}]),
            history_max_length=history_max_length,
        )


def test_sequential_ranking_dataset_builds_and_truncates_histories_across_all_splits() -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())

    full_seq = BaseSequentialModelDataset.from_task_dataset(prepared, model_config=ModelConfig(name="stub"))
    columns = [USER_ID, ITEM_ID, TIMESTAMP, LABEL, HISTORY_ITEM_IDS]
    assert _rows(full_seq.get_train_dataset(), columns) == [
        {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1, LABEL: 1.0, HISTORY_ITEM_IDS: ()},
        {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 1.0, HISTORY_ITEM_IDS: (0,)},
        {USER_ID: 1, ITEM_ID: 4, TIMESTAMP: 1, LABEL: 1.0, HISTORY_ITEM_IDS: ()},
        {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0, HISTORY_ITEM_IDS: (4,)},
    ]
    assert _rows(full_seq.get_eval_dataset("valid"), columns) == [
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0, HISTORY_ITEM_IDS: (0, 1)},
        {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0, HISTORY_ITEM_IDS: (4, 5)},
    ]
    assert _rows(full_seq.get_eval_dataset("test"), columns) == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0, HISTORY_ITEM_IDS: (0, 1, 2)},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0, HISTORY_ITEM_IDS: (4, 5, 6)},
    ]

    # Truncating to 1 exercises truncation inside valid/test AND keeps at most 1 item everywhere.
    trunc_seq = BaseSequentialModelDataset.from_task_dataset(
        prepared,
        model_config=SequentialModelConfig(name="stub", history_max_length=2),
    )
    assert _rows(trunc_seq.get_eval_dataset("test"), columns) == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0, HISTORY_ITEM_IDS: (1, 2)},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0, HISTORY_ITEM_IDS: (5, 6)},
    ]


def test_sequential_dataset_truncates_inside_train_split() -> None:
    # Give user 0 four training items so history_max_length=2 truncates inside train itself.
    from recbole3.dataset import SplitConfig

    prepared = StubRankingDataset(
        StubRankingDatasetConfig(
            split=SplitConfig(strategy="leave_one_out", order="chronological", per_user=True, valid_holdout_num=0, test_holdout_num=0)
        )
    ).prepare(eval_config=labeled_eval_config())
    seq = BaseSequentialModelDataset.from_task_dataset(
        prepared,
        model_config=SequentialModelConfig(name="stub", history_max_length=2),
    )
    user0_histories = seq.get_train_dataset().frame.loc[seq.get_train_dataset().frame[USER_ID] == 0, HISTORY_ITEM_IDS].tolist()
    assert user0_histories == [(), (0,), (0, 1), (1, 2)]


def test_sequential_retrieval_dataset_preserves_eval_contract_and_truncates() -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())

    full_seq = BaseSequentialModelDataset.from_task_dataset(prepared, model_config=ModelConfig(name="stub"))
    eval_columns = [USER_ID, ITEM_ID, TIMESTAMP, LABEL, SEEN_ITEM_IDS, HISTORY_ITEM_IDS]
    assert _rows(full_seq.get_eval_dataset("test"), eval_columns) == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1, 2), HISTORY_ITEM_IDS: (0, 1, 2)},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5, 6), HISTORY_ITEM_IDS: (4, 5, 6)},
    ]

    trunc_seq = BaseSequentialModelDataset.from_task_dataset(
        prepared,
        model_config=SequentialModelConfig(name="stub", history_max_length=2),
    )
    assert _rows(trunc_seq.get_eval_dataset("test"), eval_columns) == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1, 2), HISTORY_ITEM_IDS: (1, 2)},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5, 6), HISTORY_ITEM_IDS: (5, 6)},
    ]


def test_sequential_dataset_rejects_non_frame_dataset_split() -> None:
    class _NonFrameDataset(Dataset):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int):
            return {"index": index}

    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    prepared._train_dataset = _NonFrameDataset()

    with pytest.raises(TypeError, match="FrameDataset"):
        BaseSequentialModelDataset.from_task_dataset(prepared, model_config=ModelConfig(name="stub"))
