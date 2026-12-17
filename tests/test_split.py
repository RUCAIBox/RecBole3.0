from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import pytest

from recbole3.dataset import (
    BaseDatasetParser,
    BaseTaskDataset,
    CANDIDATE_ITEM_IDS,
    ITEM_ID,
    LABEL,
    ParsedData,
    SEEN_ITEM_IDS,
    SplitConfig,
    TIMESTAMP,
    USER_ID,
)
from recbole3.dataset.base import DatasetConfig
from recbole3.evaluation import EvalConfig
from tests.stubs import (
    StubDataset,
    StubDatasetConfig,
    StubRankingDataset,
    StubRankingDatasetConfig,
    full_eval_config,
    labeled_eval_config,
    sampled_eval_config,
)


def _rows(dataset, columns: list[str] | None = None) -> list[dict]:
    frame = dataset.frame
    if columns is not None:
        frame = frame.loc[:, columns]
    return frame.to_dict("records")


def _make_custom_dataset(parsed: ParsedData, split: SplitConfig) -> BaseTaskDataset:
    @dataclass(slots=True)
    class CustomConfig(DatasetConfig):
        name: str = field(default="custom_split_dataset")
        split: SplitConfig = field(default_factory=lambda: split)

    class CustomParser(BaseDatasetParser):
        def parse(self) -> ParsedData:
            return parsed

    class CustomDataset(BaseTaskDataset):
        config_cls = CustomConfig
        parser_cls = CustomParser

    return CustomDataset(CustomConfig())


def test_unprepared_dataset_access_and_invalid_protocol_raise() -> None:
    dataset = StubRankingDataset(StubRankingDatasetConfig())
    with pytest.raises(RuntimeError, match="must be prepared"):
        dataset.get_train_dataset()
    with pytest.raises(RuntimeError, match="must be prepared"):
        _ = dataset.task

    with pytest.raises(ValueError, match="only supports eval protocols 'labeled', 'full', and 'sampled'"):
        dataset.prepare(eval_config=EvalConfig(protocol="invalid_protocol"))  # type: ignore[arg-type]


def test_ratio_split_with_chronological_order_and_per_user_groups() -> None:
    prepared = StubRankingDataset(
        StubRankingDatasetConfig(
            split=SplitConfig(
                strategy="ratio",
                order="chronological",
                per_user=True,
                train_ratio=0.5,
                valid_ratio=0.25,
                test_ratio=0.25,
            )
        )
    ).prepare(eval_config=labeled_eval_config())

    columns = [USER_ID, ITEM_ID, TIMESTAMP, LABEL]
    assert _rows(prepared.get_train_dataset(), columns) == [
        {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1, LABEL: 1.0},
        {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 1.0},
        {USER_ID: 1, ITEM_ID: 4, TIMESTAMP: 1, LABEL: 1.0},
        {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0},
    ]
    assert _rows(prepared.get_eval_dataset("valid"), columns) == [
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0},
        {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0},
    ]
    assert _rows(prepared.get_eval_dataset("test"), columns) == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0},
    ]


def test_ratio_split_uses_all_three_ratios_and_largest_remainder() -> None:
    prepared = StubRankingDataset(
        StubRankingDatasetConfig(
            split=SplitConfig(
                strategy="ratio",
                order="chronological",
                per_user=False,
                train_ratio=2,
                valid_ratio=1,
                test_ratio=1,
            )
        )
    ).prepare(eval_config=labeled_eval_config())

    assert prepared.get_train_dataset().frame[ITEM_ID].tolist() == [0, 4, 1, 5]
    assert prepared.get_eval_dataset("valid").frame[ITEM_ID].tolist() == [2, 6]
    assert prepared.get_eval_dataset("test").frame[ITEM_ID].tolist() == [3, 7]

    # 5 interactions split 0.5 / 0.25 / 0.25 -> expected [2.5, 1.25, 1.25] -> largest remainder gives [3, 1, 1].
    five_rows = pd.DataFrame(
        [{USER_ID: 0, ITEM_ID: i, TIMESTAMP: i + 1, LABEL: 1.0} for i in range(5)]
    )
    five_ds = _make_custom_dataset(
        ParsedData(interactions=five_rows),
        SplitConfig(strategy="ratio", order="chronological", per_user=False, train_ratio=0.5, valid_ratio=0.25, test_ratio=0.25),
    ).prepare(eval_config=labeled_eval_config())
    assert (
        len(five_ds.get_train_dataset()),
        len(five_ds.get_eval_dataset("valid")),
        len(five_ds.get_eval_dataset("test")),
    ) == (3, 1, 1)


def test_chronological_sort_reorders_unsorted_timestamps_and_remaps_string_ids() -> None:
    unsorted = pd.DataFrame(
        [
            {USER_ID: "u_b", ITEM_ID: "i_late", TIMESTAMP: 30, LABEL: 1.0},
            {USER_ID: "u_b", ITEM_ID: "i_early", TIMESTAMP: 10, LABEL: 1.0},
            {USER_ID: "u_b", ITEM_ID: "i_mid", TIMESTAMP: 20, LABEL: 1.0},
        ]
    )
    prepared = _make_custom_dataset(
        ParsedData(interactions=unsorted, user_table=None, item_table=None),
        SplitConfig(strategy="leave_one_out", order="chronological", per_user=True, valid_holdout_num=1, test_holdout_num=1),
    ).prepare(eval_config=labeled_eval_config())

    assert prepared.get_num_users() == 1
    assert prepared.get_num_items() == 3
    assert prepared.get_interactions()[TIMESTAMP].tolist() == [10, 20, 30]
    assert prepared.get_train_dataset().frame[TIMESTAMP].tolist() == [10]
    assert prepared.get_eval_dataset("valid").frame[TIMESTAMP].tolist() == [20]
    assert prepared.get_eval_dataset("test").frame[TIMESTAMP].tolist() == [30]


def test_leave_one_out_clamps_small_users() -> None:
    interactions = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 1, TIMESTAMP: 1, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 2, TIMESTAMP: 2, LABEL: 1.0},
        ]
    )
    prepared = _make_custom_dataset(
        ParsedData(interactions=interactions),
        SplitConfig(strategy="leave_one_out", order="chronological", per_user=True, valid_holdout_num=1, test_holdout_num=1),
    ).prepare(eval_config=labeled_eval_config())

    assert len(prepared.get_train_dataset()) == 0
    assert prepared.get_eval_dataset("valid").frame[[USER_ID, ITEM_ID]].to_dict("records") == [{USER_ID: 1, ITEM_ID: 1}]
    assert prepared.get_eval_dataset("test").frame[[USER_ID, ITEM_ID]].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 0},
        {USER_ID: 1, ITEM_ID: 2},
    ]


def test_random_per_user_split_is_deterministic_and_seed_sensitive() -> None:
    split_a = SplitConfig(
        strategy="ratio",
        order="random",
        per_user=True,
        train_ratio=0.5,
        valid_ratio=0.25,
        test_ratio=0.25,
        seed=17,
    )
    prepared_a = StubRankingDataset(StubRankingDatasetConfig(split=split_a)).prepare(eval_config=labeled_eval_config())
    prepared_b = StubRankingDataset(StubRankingDatasetConfig(split=split_a)).prepare(eval_config=labeled_eval_config())

    assert prepared_a.get_train_dataset().frame.equals(prepared_b.get_train_dataset().frame)
    assert prepared_a.get_eval_dataset("valid").frame.equals(prepared_b.get_eval_dataset("valid").frame)
    assert prepared_a.get_eval_dataset("test").frame.equals(prepared_b.get_eval_dataset("test").frame)

    other_order_found = False
    for alt_seed in range(18, 40):
        split_alt = SplitConfig(
            strategy="ratio",
            order="random",
            per_user=True,
            train_ratio=0.5,
            valid_ratio=0.25,
            test_ratio=0.25,
            seed=alt_seed,
        )
        prepared_alt = StubRankingDataset(StubRankingDatasetConfig(split=split_alt)).prepare(eval_config=labeled_eval_config())
        assert sorted(prepared_alt.get_interactions()[ITEM_ID].tolist()) == list(range(8))
        if not prepared_alt.get_train_dataset().frame.equals(prepared_a.get_train_dataset().frame):
            other_order_found = True
            break
    assert other_order_found


def test_retrieval_prepare_filters_non_positive_labels_and_keeps_null_labels() -> None:
    interactions = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 0.0},
            {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: None},
            {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: -1.0},
            {USER_ID: 0, ITEM_ID: 4, TIMESTAMP: 5, LABEL: 1.0},
        ]
    )
    prepared = _make_custom_dataset(
        ParsedData(interactions=interactions),
        SplitConfig(strategy="leave_one_out", order="chronological", per_user=True, valid_holdout_num=2, test_holdout_num=1),
    ).prepare(eval_config=full_eval_config())

    # Valid slice has items 2 (label=None -> kept) and 3 (label=-1 -> filtered).
    # Train slice has item 0 (label=1 -> seen) and item 1 (label=0 -> excluded from seen history).
    assert _rows(prepared.get_eval_dataset("valid"), [USER_ID, ITEM_ID, SEEN_ITEM_IDS]) == [
        {USER_ID: 0, ITEM_ID: 2, SEEN_ITEM_IDS: (0,)},
    ]
    assert _rows(prepared.get_eval_dataset("test"), [USER_ID, ITEM_ID, SEEN_ITEM_IDS]) == [
        {USER_ID: 0, ITEM_ID: 4, SEEN_ITEM_IDS: (0, 2)},
    ]


def test_retrieval_prepare_builds_request_level_eval_records() -> None:
    prepared = StubDataset(
        StubDatasetConfig(
            split=SplitConfig(
                strategy="leave_one_out",
                order="chronological",
                per_user=True,
                valid_holdout_num=1,
                test_holdout_num=1,
            )
        )
    ).prepare(eval_config=full_eval_config())

    assert _rows(prepared.get_train_dataset(), [USER_ID, ITEM_ID, TIMESTAMP, LABEL]) == [
        {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1, LABEL: 1.0},
        {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 1.0},
        {USER_ID: 1, ITEM_ID: 4, TIMESTAMP: 1, LABEL: 1.0},
        {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0},
    ]
    assert _rows(prepared.get_eval_dataset("valid"), [USER_ID, ITEM_ID, TIMESTAMP, LABEL, SEEN_ITEM_IDS]) == [
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1)},
        {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5)},
    ]
    assert _rows(prepared.get_eval_dataset("test"), [USER_ID, ITEM_ID, TIMESTAMP, LABEL, SEEN_ITEM_IDS]) == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1, 2)},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5, 6)},
    ]


def test_retrieval_prepare_expands_seen_history_within_split() -> None:
    prepared = StubDataset(
        StubDatasetConfig(
            split=SplitConfig(
                strategy="leave_one_out",
                order="chronological",
                per_user=True,
                valid_holdout_num=2,
                test_holdout_num=1,
            )
        )
    ).prepare(eval_config=full_eval_config())

    assert _rows(prepared.get_eval_dataset("valid"), [USER_ID, ITEM_ID, TIMESTAMP, LABEL, SEEN_ITEM_IDS]) == [
        {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 1.0, SEEN_ITEM_IDS: (0,)},
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1)},
        {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0, SEEN_ITEM_IDS: (4,)},
        {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5)},
    ]


def test_retrieval_eval_frame_keeps_first_seen_unique_histories() -> None:
    dataset = StubDataset(StubDatasetConfig())
    history = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 1, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 2, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 3, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 1, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0},
        ]
    )
    positives = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 4, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 5, LABEL: 1.0},
            {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 6, LABEL: 1.0},
            {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0},
        ]
    )

    requests = dataset._build_retrieval_eval_frame(positives, seen_history_interactions=history)

    assert requests[[USER_ID, ITEM_ID, SEEN_ITEM_IDS]].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 2, SEEN_ITEM_IDS: (1, 2)},
        {USER_ID: 0, ITEM_ID: 3, SEEN_ITEM_IDS: (1, 2)},
        {USER_ID: 0, ITEM_ID: 3, SEEN_ITEM_IDS: (1, 2, 3)},
        {USER_ID: 1, ITEM_ID: 6, SEEN_ITEM_IDS: (5,)},
    ]


def test_prepared_dataset_exposes_runtime_views() -> None:
    prepared = StubRankingDataset(StubRankingDatasetConfig()).prepare(eval_config=labeled_eval_config())

    train_dataset = prepared.get_train_dataset()
    valid_dataset = prepared.get_eval_dataset("valid")
    interactions = prepared.get_interactions()

    assert prepared.get_item_table()[ITEM_ID].tolist() == list(range(8))
    assert prepared.get_num_items() == 8
    assert train_dataset[0] == {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1, LABEL: 1.0}
    assert _rows(valid_dataset, [USER_ID, ITEM_ID, TIMESTAMP, LABEL]) == [
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0},
        {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0},
    ]
    assert interactions.loc[0, ITEM_ID] == 0


def test_sampled_candidates_preserve_invariants_determinism_and_zero_item_id() -> None:
    cfg = sampled_eval_config(neg_sampling_num=2, candidate_seed=42)
    prepared_a = StubDataset(StubDatasetConfig()).prepare(eval_config=cfg)
    prepared_b = StubDataset(StubDatasetConfig()).prepare(eval_config=cfg)
    frame_a = prepared_a.get_eval_dataset("test").frame
    candidates_a = frame_a[CANDIDATE_ITEM_IDS].tolist()
    candidates_b = prepared_b.get_eval_dataset("test").frame[CANDIDATE_ITEM_IDS].tolist()

    assert candidates_a == candidates_b
    targets = frame_a[ITEM_ID].tolist()
    for target, row in zip(targets, candidates_a):
        assert isinstance(row, tuple)
        assert len(row) == 3
        assert row[0] == target
        assert len(set(row)) == 3
        assert all(0 <= item_id < prepared_a.get_num_items() for item_id in row)

    # Verify item_id=0 is eligible as a sampled negative (not skipped as padding).
    saw_zero = any(
        0 in row[1:]
        for seed in range(20)
        for row in StubDataset(StubDatasetConfig())
        .prepare(eval_config=sampled_eval_config(neg_sampling_num=2, candidate_seed=seed))
        .get_eval_dataset("test")
        .frame[CANDIDATE_ITEM_IDS]
        .tolist()
    )
    assert saw_zero


def test_retrieval_global_chronological_ratio_builds_requests_and_respects_custom_ratios() -> None:
    # 2 users, 6 interactions each -> 5 next-item requests per user -> 10 global requests total.
    rows = []
    for step in range(6):
        rows.append({USER_ID: "u0", ITEM_ID: f"i{step}", TIMESTAMP: 100 + step * 10, LABEL: None, "rating": 5.0})
        rows.append({USER_ID: "u1", ITEM_ID: f"j{step}", TIMESTAMP: 105 + step * 10, LABEL: None, "rating": 4.0})
    prepared = _make_custom_dataset(
        ParsedData(interactions=pd.DataFrame(rows)),
        SplitConfig(
            strategy="ratio",
            order="chronological",
            per_user=False,
            train_ratio=0.7,
            valid_ratio=0.1,
            test_ratio=0.2,
        ),
    ).prepare(eval_config=full_eval_config())

    train = prepared.get_train_dataset().frame
    valid = prepared.get_eval_dataset("valid").frame
    test = prepared.get_eval_dataset("test").frame
    assert (len(train), len(valid), len(test)) == (7, 1, 2)
    # First interaction per user is strictly initial history, never a target request.
    assert all(len(history) >= 1 for history in train["history_item_ids"])
    assert train["timestamp"].is_monotonic_increasing
    assert valid["interaction_id"].tolist() == [7]
    assert test["interaction_id"].tolist() == [8, 9]
    assert test.loc[0, SEEN_ITEM_IDS] == tuple(dict.fromkeys(test.loc[0, "history_item_ids"]))
    assert len(test.loc[0, "history_timestamp"]) == len(test.loc[0, "history_item_ids"])
    assert len(test.loc[0, "history_rating"]) == len(test.loc[0, "history_item_ids"])


def test_dataset_time_window_filters_seconds_and_milliseconds() -> None:
    @dataclass(slots=True)
    class WindowConfig(DatasetConfig):
        name: str = field(default="window_dataset")

    class WindowParser(BaseDatasetParser):
        def __init__(self, config: WindowConfig, frame: pd.DataFrame):
            super().__init__(config)
            self._frame = frame

        def parse(self) -> ParsedData:
            return ParsedData(interactions=self._frame)

    for scale in (1, 1000):
        t0 = int(pd.Timestamp("2022-03-31", tz="UTC").timestamp() * scale)
        t1 = int(pd.Timestamp("2022-04-01", tz="UTC").timestamp() * scale)
        t2 = int(pd.Timestamp("2023-09-30", tz="UTC").timestamp() * scale)
        t3 = int(pd.Timestamp("2023-10-01", tz="UTC").timestamp() * scale)
        frame = pd.DataFrame(
            [
                {USER_ID: "u0", ITEM_ID: "a", TIMESTAMP: t0, LABEL: None},
                {USER_ID: "u0", ITEM_ID: "b", TIMESTAMP: t1, LABEL: None},
                {USER_ID: "u0", ITEM_ID: "c", TIMESTAMP: t2, LABEL: None},
                {USER_ID: "u0", ITEM_ID: "d", TIMESTAMP: t3, LABEL: None},
            ]
        )

        class WindowDataset(BaseTaskDataset):
            config_cls = WindowConfig
            parser_cls = WindowParser

            def __init__(self, config: WindowConfig):
                self.config = config
                self._parser = WindowParser(config, frame)
                self._eval_config = None
                self._is_prepared = False
                self._interactions = pd.DataFrame()
                self._user_table = pd.DataFrame()
                self._item_table = pd.DataFrame()
                self._num_users = 0
                self._num_items = 0

        cfg = WindowConfig(
            start_date="2022-04-01",
            end_date="2023-10-01",
            split=SplitConfig(strategy="ratio", order="chronological", per_user=False),
        )
        ds = WindowDataset(cfg).prepare(eval_config=full_eval_config())
        assert ds.get_interactions()[TIMESTAMP].tolist() == [t1, t2]
