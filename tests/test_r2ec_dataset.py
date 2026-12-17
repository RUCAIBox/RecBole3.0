from __future__ import annotations

import gzip
import json

import pandas as pd
import pytest

from recbole3.config import instantiate_dataclass
from recbole3.dataset import get_dataset_spec
from recbole3.evaluation import EvalConfig
from recbole3.model.bigrec.config import BIGRecConfig
from recbole3.model.bigrec.data import BIGRecModelDataset
from recbole3.model.hstu.config import HSTUConfig
from recbole3.model.hstu.data import HSTUModelDataset
from recbole3.model.minionerec.config import MiniOneRecConfig
from recbole3.model.minionerec.data import MiniOneRecSIDCodec, build_sequence_sft_examples
from recbole3.model.minionerec.trainer import MiniOneRecGenerationCollator
from recbole3.model.r2ec.data import native_payload
from recbole3.run import compose_config


_PRESETS = [
    ("amazon2023_ts_instruments", "Musical_Instruments", "2022-04-01"),
    ("amazon2023_ts_games", "Video_Games", "2021-01-01"),
]


@pytest.mark.parametrize(("preset", "category", "start_date"), _PRESETS)
def test_temporal_presets_compose_amazon2023_retrieval(preset, category, start_date):
    cfg = compose_config([f"+experiment={preset}", "model=bigrec"])
    assert cfg.dataset.name == "amazon2023_retrieval"
    assert cfg.dataset.category == category
    assert cfg.dataset.kcore == "5core"
    assert cfg.dataset.metadata_mode == "fields"
    assert cfg.dataset.start_date == start_date
    assert cfg.dataset.end_date == "2023-10-01"
    assert cfg.dataset.clean_catalog is True
    assert cfg.dataset.split.strategy == "ratio"
    assert cfg.dataset.split.order == "chronological"
    assert cfg.dataset.split.per_user is False


@pytest.fixture(params=_PRESETS, ids=[item[0] for item in _PRESETS])
def cohort(request, tmp_path):
    preset, category, start_date = request.param
    start = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    ratings = tmp_path / f"{category}.csv.gz"
    metadata = tmp_path / f"meta_{category}.jsonl.gz"
    rows = [("u", str(i % 3), start + i, 4) for i in range(11)]
    rows.extend([("u", "0", start - 1, 4), ("u", "0", 1696118400000, 4)])
    pd.DataFrame(rows[::-1], columns=["user_id", "parent_asin", "timestamp", "rating"]).assign(
        parent_asin=lambda df: "A" + df.parent_asin
    ).to_csv(ratings, index=False)
    with gzip.open(metadata, "wt", encoding="utf-8") as file:
        for i in (2, 0, 1):
            item = {
                "parent_asin": f"A{i}",
                "price": "3",
                "title": f"Title {i}" if i else "",
                "average_rating": 4.0,
                "rating_number": 2,
                "details": {"Brand": "Demo", "Item model number": "X"},
                "description": [f"Desc {i}"],
            }
            file.write(json.dumps(item) + "\n")
    cfg = compose_config([f"+experiment={preset}", "model=bigrec", f"dataset.source_path={tmp_path.as_posix()}"])
    spec = get_dataset_spec(cfg.dataset.name)
    return spec.dataset_cls(instantiate_dataclass(spec.config_cls, cfg.dataset)).prepare(
        eval_config=EvalConfig(protocol="full")
    )


def test_temporal_splits_and_bigrec_hstu_r2ec_compatibility(cohort):
    train = cohort.get_train_dataset().frame
    assert train["interaction_id"].tolist() == list(range(8))
    assert train.loc[0, "history_item_ids"] == (1,)
    assert train.loc[0, "item_id"] == 2
    assert cohort.get_eval_dataset("valid").frame.loc[0, "interaction_id"] == 8
    test = cohort.get_eval_dataset("test").frame
    assert test.loc[0, "interaction_id"] == 9
    assert test.loc[0, "seen_item_ids"] == (1, 2, 0)

    # BIGRec resolves missing titles in-place without invalidating precomputed histories.
    model_data = BIGRecModelDataset.from_task_dataset(cohort, model_config=BIGRecConfig(history_max_length=2))
    assert model_data.get_item_table().title.tolist() == ["Title 2", "Demo X", "Title 1"]
    assert cohort.get_item_table().title.iloc[1] == ""
    assert model_data.get_eval_dataset("test").frame.loc[0, "history_item_ids"] == (0, 1)
    assert model_data.get_train_dataset().frame.loc[0, "history_item_ids"] == (1,)

    # HSTU preserves precomputed item + timestamp histories and respects model.history_max_length.
    hstu_data = HSTUModelDataset.from_task_dataset(cohort, model_config=HSTUConfig(history_max_length=2))
    assert hstu_data.get_eval_dataset("test").frame.loc[0, "history_item_ids"] == (0, 1)
    assert len(hstu_data.get_eval_dataset("test").frame.loc[0, "history_timestamps"]) == 2

    # R2ec native export maps 0-based IDs to dense 1-based native IDs and truncates to history_max_length.
    payload = native_payload(cohort, history_max_length=3)
    assert [row["item_id"] for row in payload["item_info"]] == [1, 2, 3, 0]
    assert len(payload["test"][0]["history_item_id"]) == 3
    assert payload["test"][0]["user_id"] == "u"


def test_minionerec_preserves_prefix_and_masks_unique_items(cohort, tmp_path):
    sid = tmp_path / "sid.json"
    sid.write_text(json.dumps({str(i): [f"<a_{i}>"] for i in range(3)}), encoding="utf-8")
    codec = MiniOneRecSIDCodec.from_file(str(sid), num_items=3)
    config = MiniOneRecConfig(history_max_length=4)
    train = build_sequence_sft_examples(config, codec, cohort, split="train", eval_prompt=False)
    assert len(train) == 8 and "<a_1>" in train[0]["input"]
    test = build_sequence_sft_examples(config, codec, cohort, split="test", eval_prompt=True)
    assert "<a_1>, <a_2>, <a_0>, <a_1>" in test[0]["input"]
    assert test[0]["seen_item_ids"] == (1, 2, 0)

    class Tokenizer:
        def encode(self, text):
            return list(text.encode())

    collator = MiniOneRecGenerationCollator(config, cohort, Tokenizer(), codec)
    record = cohort.get_eval_dataset("test").frame.iloc[0].to_dict()
    prompt = bytes(collator._encode_record(record)["input_ids"]).decode()
    assert "<a_1>, <a_2>, <a_0>, <a_1>" in prompt
