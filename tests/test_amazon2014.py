from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from recbole3.dataset import (
    Amazon2014RetrievalConfig,
    Amazon2014RetrievalDataset,
    Amazon2014RetrievalParser,
    ITEM_ID,
    LABEL,
    SEEN_ITEM_IDS,
    SplitConfig,
    TIMESTAMP,
    USER_ID,
    get_dataset_spec,
)
from recbole3.run import compose_config, run_experiment
from tests.stubs import full_eval_config, write_hydra_stub_configs


def _build_config(root: Path, *, metadata_mode: str = "sentence", **overrides: Any) -> Amazon2014RetrievalConfig:
    kwargs: dict[str, Any] = {
        "download_dir": str(root / "raw"),
        "processed_dir": str(root / "processed"),
        "category": "Beauty",
        "metadata_mode": metadata_mode,
        "download_source": "snap",
        "split": SplitConfig(
            strategy="leave_one_out",
            order="chronological",
            per_user=True,
            valid_holdout_num=1,
            test_holdout_num=1,
        ),
    }
    kwargs.update(overrides)
    return Amazon2014RetrievalConfig(**kwargs)


def _write_json_gz(path: Path, rows: list[dict[str, Any]], *, python_literal: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write((repr(row) if python_literal else json.dumps(row)) + "\n")


def _write_amazon2014_source(root: Path) -> None:
    raw_dir = root / "raw" / "amazon2014" / "Beauty"
    _write_json_gz(
        raw_dir / "reviews_Beauty_5.json.gz",
        [
            {"reviewerID": "u1", "asin": "A", "unixReviewTime": 1, "overall": 5.0},
            {"reviewerID": "u1", "asin": "B", "unixReviewTime": 2, "overall": 2.0},
            {"reviewerID": "u1", "asin": "C", "unixReviewTime": 3, "overall": 4.0},
            {"reviewerID": "u2", "asin": "B", "unixReviewTime": 1, "overall": 3.0},
            {"reviewerID": "u2", "asin": "D", "unixReviewTime": 2, "overall": 5.0},
            {"reviewerID": "u2", "asin": "E", "unixReviewTime": 3, "overall": 1.0},
        ],
        python_literal=True,
    )
    _write_json_gz(
        raw_dir / "meta_Beauty.json.gz",
        [
            {
                "asin": "A",
                "title": "<b>Alpha</b>",
                "price": "$1.00",
                "brand": "BrandA",
                "feature": ["Fast", "Light"],
                "categories": [["Beauty", "Skin"]],
                "description": ["Line1\nLine2"],
            },
            {"asin": "B", "title": "Bravo", "feature": ["Durable"], "categories": ["Beauty"], "description": ["Tabbed\ttext"]},
            {"asin": "C", "title": "Charlie", "feature": [], "categories": ["Beauty"], "description": ["Desc"]},
            {"asin": "D", "title": "Delta", "feature": ["Heavy"], "categories": ["Beauty"], "description": ["Desc"]},
        ],
    )


def test_amazon2014_registry_and_defaults() -> None:
    spec = get_dataset_spec("amazon2014_retrieval")
    assert spec.dataset_cls is Amazon2014RetrievalDataset
    assert spec.config_cls is Amazon2014RetrievalConfig
    assert spec.dataset_cls.parser_cls is Amazon2014RetrievalParser

    cfg = compose_config(overrides=["dataset=amazon2014_retrieval"])
    assert cfg.dataset.name == "amazon2014_retrieval"
    assert cfg.dataset.category == "Beauty"
    assert cfg.dataset.metadata_mode == "sentence"
    assert cfg.dataset.download_source == "snap"
    assert cfg.dataset.refresh_cache is False
    assert cfg.dataset.split.strategy == "leave_one_out"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"category": "NoSuchCategory"}, "not available"),
        ({"metadata_mode": "invalid"}, "Unsupported metadata_mode"),
        ({"download_source": "invalid"}, "Unsupported download_source"),
    ],
)
def test_amazon2014_rejects_invalid_source_config(tmp_path: Path, overrides: dict[str, Any], match: str) -> None:
    parser = Amazon2014RetrievalParser(_build_config(tmp_path, **overrides))
    with pytest.raises(ValueError, match=match):
        parser.parse()


def test_amazon2014_parser_materializes_reuses_and_refreshes_caches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _write_amazon2014_source(tmp_path)
    parser = Amazon2014RetrievalParser(_build_config(tmp_path))
    first = parser.parse()

    assert len(first.interactions) == 6
    assert (tmp_path / "raw" / "amazon2014" / "Beauty" / "reviews.jsonl").exists()
    assert (tmp_path / "raw" / "amazon2014" / "Beauty" / "meta.jsonl").exists()
    assert (tmp_path / "processed" / "amazon2014_retrieval" / "Beauty" / "sentence" / "interactions.jsonl").exists()

    monkeypatch.setattr(
        Amazon2014RetrievalParser,
        "_build_parsed_data",
        lambda self: (_ for _ in ()).throw(AssertionError("should reuse parsed cache")),
    )
    second = parser.parse()
    first_inter = first.interactions.copy()
    second_inter = second.interactions.copy()
    first_inter[LABEL] = first_inter[LABEL].astype(object).where(first_inter[LABEL].notna(), None)
    second_inter[LABEL] = second_inter[LABEL].astype(object).where(second_inter[LABEL].notna(), None)
    pd.testing.assert_frame_equal(second_inter, first_inter, check_dtype=False)

    # refresh_cache=True must bypass cached data and invoke _build_parsed_data.
    rebuilt = {"called": False}
    monkeypatch.undo()
    orig_build = Amazon2014RetrievalParser._build_parsed_data

    def tracking_build(self):
        rebuilt["called"] = True
        return orig_build(self)

    monkeypatch.setattr(Amazon2014RetrievalParser, "_build_parsed_data", tracking_build)
    Amazon2014RetrievalParser(_build_config(tmp_path, refresh_cache=True)).parse()
    assert rebuilt["called"] is True


def test_amazon2014_parser_rebuilds_stale_parsed_cache_without_overall(tmp_path: Path) -> None:
    _write_amazon2014_source(tmp_path)
    stale_cache = tmp_path / "processed" / "amazon2014_retrieval" / "Beauty" / "sentence"
    stale_cache.mkdir(parents=True)
    pd.DataFrame([{USER_ID: "old_user", ITEM_ID: "old_item", TIMESTAMP: 1, LABEL: None}]).to_json(
        stale_cache / "interactions.jsonl", orient="records", lines=True
    )
    pd.DataFrame([{USER_ID: "old_user"}]).to_json(stale_cache / "users.jsonl", orient="records", lines=True)
    pd.DataFrame([{ITEM_ID: "old_item", "metadata_text": "old metadata"}]).to_json(
        stale_cache / "items.jsonl", orient="records", lines=True
    )

    parsed = Amazon2014RetrievalParser(_build_config(tmp_path)).parse()

    assert parsed.interactions["overall"].tolist() == [5, 2, 4, 3, 5, 1]
    assert parsed.user_table[USER_ID].tolist() == ["u1", "u2"]


def test_amazon2014_parser_sentence_and_fields_metadata_modes(tmp_path: Path) -> None:
    _write_amazon2014_source(tmp_path)
    sentence_parsed = Amazon2014RetrievalParser(_build_config(tmp_path, metadata_mode="sentence")).parse()

    assert sentence_parsed.interactions[[USER_ID, ITEM_ID, TIMESTAMP, LABEL]].to_dict("records") == [
        {USER_ID: "u1", ITEM_ID: "A", TIMESTAMP: 1, LABEL: None},
        {USER_ID: "u1", ITEM_ID: "B", TIMESTAMP: 2, LABEL: None},
        {USER_ID: "u1", ITEM_ID: "C", TIMESTAMP: 3, LABEL: None},
        {USER_ID: "u2", ITEM_ID: "B", TIMESTAMP: 1, LABEL: None},
        {USER_ID: "u2", ITEM_ID: "D", TIMESTAMP: 2, LABEL: None},
        {USER_ID: "u2", ITEM_ID: "E", TIMESTAMP: 3, LABEL: None},
    ]
    assert sentence_parsed.interactions["overall"].tolist() == [5, 2, 4, 3, 5, 1]
    assert sentence_parsed.user_table[USER_ID].tolist() == ["u1", "u2"]
    assert sentence_parsed.item_table[ITEM_ID].tolist() == ["A", "B", "C", "D", "E"]
    first_meta = sentence_parsed.item_table.loc[sentence_parsed.item_table[ITEM_ID] == "A", "metadata_text"].item()
    assert "<b>" not in first_meta and "Alpha" in first_meta and "Fast, Light" in first_meta and "Line1 Line2" in first_meta
    assert sentence_parsed.item_table.loc[sentence_parsed.item_table[ITEM_ID] == "E", "metadata_text"].item() == ""

    fields_parsed = Amazon2014RetrievalParser(_build_config(tmp_path, metadata_mode="fields")).parse()
    first_item = fields_parsed.item_table.loc[fields_parsed.item_table[ITEM_ID] == "A"].iloc[0].to_dict()
    missing_item = fields_parsed.item_table.loc[fields_parsed.item_table[ITEM_ID] == "E"].iloc[0].to_dict()
    assert (first_item["title"], first_item["brand"], first_item["feature"], first_item["categories"], first_item["description"]) == (
        "Alpha",
        "BrandA",
        "Fast, Light",
        "Beauty, Skin",
        "Line1 Line2",
    )
    assert (missing_item["title"], missing_item["brand"], missing_item["metadata_text"]) == ("", "", "")


def test_amazon2014_prepare_and_run_experiment_smoke(tmp_path: Path, stub_tables: None) -> None:
    _write_amazon2014_source(tmp_path)
    prepared = Amazon2014RetrievalDataset(_build_config(tmp_path, metadata_mode="none")).prepare(
        eval_config=full_eval_config()
    )
    assert prepared.get_train_dataset().frame[[USER_ID, ITEM_ID, TIMESTAMP]].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 0, TIMESTAMP: 1},
        {USER_ID: 1, ITEM_ID: 1, TIMESTAMP: 1},
    ]
    assert prepared.get_eval_dataset("test").frame[[USER_ID, ITEM_ID, TIMESTAMP, SEEN_ITEM_IDS]].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, SEEN_ITEM_IDS: (0, 1)},
        {USER_ID: 1, ITEM_ID: 4, TIMESTAMP: 3, SEEN_ITEM_IDS: (1, 3)},
    ]

    config_dir = write_hydra_stub_configs(
        tmp_path,
        dataset_name="amazon2014_retrieval",
        model_name="stub_model",
        dataset_yaml="\n".join(
            [
                "name: amazon2014_retrieval",
                "category: Beauty",
                "metadata_mode: none",
                "download_source: snap",
                f"download_dir: {(tmp_path / 'raw').as_posix()}",
                f"processed_dir: {(tmp_path / 'processed').as_posix()}",
                "refresh_cache: false",
                "split:",
                "  strategy: leave_one_out",
                "  order: chronological",
                "  per_user: true",
                "  valid_holdout_num: 1",
                "  test_holdout_num: 1",
            ]
        ),
        model_yaml="\n".join(
            [
                "# @package _global_",
                "",
                "model:",
                "  name: stub_model",
                "trainer:",
                "  batch_size: 2",
                "  shuffle: false",
                "  optimizer:",
                "    name: SGD",
                "    kwargs:",
                "      lr: 0.001",
                "  eval:",
                "    protocol: sampled",
                "    neg_sampling_num: 2",
                "    candidate_seed: 7",
                "    metrics:",
                "      - name: recall",
                "        ks: [3]",
            ]
        ),
    )

    result = run_experiment(compose_config(config_dir=config_dir))
    assert (result["prepared_data"].get_num_users(), result["prepared_data"].get_num_items()) == (2, 5)
    assert len(result["prepared_data"].get_train_dataset()) == 2
    assert result["test"]["protocol"] == "sampled"
