from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import replace

import pandas as pd
import pytest

from recbole3.config import instantiate_dataclass
from recbole3.dataset import get_dataset_spec
from recbole3.dataset.amazon2023 import r2ec
from recbole3.evaluation import EvalConfig
from recbole3.model.bigrec.config import BIGRecConfig
from recbole3.model.bigrec.data import BIGRecModelDataset
from recbole3.model.minionerec.config import MiniOneRecConfig
from recbole3.model.minionerec.data import MiniOneRecSIDCodec, build_sequence_sft_examples
from recbole3.model.minionerec.trainer import MiniOneRecGenerationCollator
from recbole3.run import compose_config


@pytest.mark.parametrize("name", ["r2ec_instruments", "r2ec_games"])
def test_registry_defaults_select_the_requested_catalog(name):
    spec = get_dataset_spec(name)
    config = spec.config_cls()
    assert config.name == name
    assert spec.dataset_cls.parser_cls(config).data_dir.name == name


@pytest.fixture(params=["r2ec_instruments", "r2ec_games"])
def cohort(request, tmp_path, monkeypatch):
    name = request.param
    domain = r2ec.DOMAINS[name]
    start = int(pd.Timestamp(domain.start, tz="UTC").timestamp() * 1000)
    ratings = tmp_path / f"{domain.category}.csv.gz"
    metadata = tmp_path / f"meta_{domain.category}.jsonl.gz"
    rows = [("u", str(i % 3), start + i, 4) for i in range(11)]
    rows.extend([("u", "0", start - 1, 4), ("u", "0", 1696118400000, 4)])
    pd.DataFrame(rows[::-1], columns=["user_id", "parent_asin", "timestamp", "rating"]).assign(
        parent_asin=lambda df: "A" + df.parent_asin
    ).to_csv(ratings, index=False)
    with gzip.open(metadata, "wt", encoding="utf-8") as file:
        for i in (2, 0, 1):
            item = {"parent_asin": f"A{i}", "price": "3", "title": f"Title {i}" if i else "",
                    "average_rating": 4.0, "rating_number": 2, "details": {"Brand": "Demo", "Item model number": "X"}}
            file.write(json.dumps(item) + "\n")
    monkeypatch.setitem(r2ec.DOMAINS, name, replace(
        domain, num_items=3, sizes=(8, 1, 1),
        ratings_hash=hashlib.sha256(ratings.read_bytes()).hexdigest(),
        metadata_hash=hashlib.sha256(metadata.read_bytes()).hexdigest(),
    ))
    cfg = compose_config([f"dataset={name}", "model=bigrec", f"dataset.source_path={tmp_path.as_posix()}"])
    spec = get_dataset_spec(name)
    return spec.dataset_cls(instantiate_dataclass(spec.config_cls, cfg.dataset)).prepare(eval_config=EvalConfig(protocol="full"))


def test_fixed_splits_and_bigrec_catalog(cohort):
    train = cohort.get_train_dataset().frame
    assert train["interaction_id"].tolist() == list(range(8))
    assert train.loc[0, "history_item_ids"] == (1,)
    assert train.loc[0, "item_id"] == 2
    assert cohort.get_eval_dataset("valid").frame.loc[0, "interaction_id"] == 8
    test = cohort.get_eval_dataset("test").frame
    assert test.loc[0, "interaction_id"] == 9
    assert test.loc[0, "seen_item_ids"] == (1, 2, 0)

    model_data = BIGRecModelDataset.from_task_dataset(cohort, model_config=BIGRecConfig(history_max_length=2))
    assert model_data.get_item_table().title.tolist() == ["Title 2", "Demo X", "Title 1"]
    assert cohort.get_item_table().title.iloc[1] == ""
    assert model_data.get_eval_dataset("test").frame.loc[0, "history_item_ids"] == (0, 1)
    assert model_data.get_train_dataset().frame.loc[0, "history_item_ids"] == (1,)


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


def test_r2ec_cache_only_publishes_verified_assets(tmp_path, monkeypatch):
    source = tmp_path / "sample.gz"
    cache = tmp_path / "cache"
    monkeypatch.setattr(r2ec, "_BASE", tmp_path.as_uri() + "/")
    digest = hashlib.sha256(b"original").hexdigest()
    source.write_bytes(b"partial")
    with pytest.raises(ValueError, match="SHA-256"):
        r2ec._asset(cache, source.name, digest, download=True)
    assert not (cache / source.name).exists()
    source.write_bytes(b"original")
    r2ec._asset(cache, source.name, digest, download=True)
    source.unlink()
    assert r2ec._asset(cache, source.name, digest, download=True).read_bytes() == b"original"
