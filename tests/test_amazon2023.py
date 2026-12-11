from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import recbole3.dataset.amazon2023 as amazon2023_module
from recbole3.dataset import (
    Amazon2023RetrievalConfig,
    Amazon2023RetrievalDataset,
    Amazon2023RetrievalParser,
    ITEM_ID,
    LABEL,
    SEEN_ITEM_IDS,
    SplitConfig,
    TIMESTAMP,
    USER_ID,
    get_dataset_spec,
)
from recbole3.dataset.amazon2023 import utils as amazon2023_utils
from recbole3.run import compose_config, run_experiment
from tests.stubs import full_eval_config, write_hydra_stub_configs


def _reviews_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"user_id": "u1", "parent_asin": "A", "rating": 5.0, "timestamp": 1},
            {"user_id": "u1", "parent_asin": "B", "rating": 4.0, "timestamp": 2},
            {"user_id": "u1", "parent_asin": "C", "rating": 3.0, "timestamp": 3},
            {"user_id": "u2", "parent_asin": "B", "rating": 5.0, "timestamp": 1},
            {"user_id": "u2", "parent_asin": "D", "rating": 4.0, "timestamp": 2},
            {"user_id": "u2", "parent_asin": "E", "rating": 3.0, "timestamp": 3},
        ]
    )


def _metadata_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "parent_asin": "A",
                "title": "<b>Alpha Pi</b>",
                "features": ["Fast", "Light"],
                "categories": ["Books", "Fiction"],
                "description": ["Line1\nLine2"],
            },
            {
                "parent_asin": "B",
                "title": "Bravo",
                "features": ["Durable"],
                "categories": ["Books"],
                "description": ["Tabbed\ttext"],
            },
            {"parent_asin": "C", "title": "Charlie", "features": [], "categories": ["Books"], "description": ["Desc"]},
            {"parent_asin": "D", "title": "Delta", "features": ["Heavy"], "categories": ["Books"], "description": ["Desc"]},
            {"parent_asin": "E", "title": "Echo", "features": ["Wide"], "categories": ["Books"], "description": ["Desc"]},
        ]
    )


def _install_fake_remote_loaders(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def resolve_subset(subset_name: str) -> pd.DataFrame:
        if subset_name.startswith("raw_meta_"):
            return _metadata_frame()
        if subset_name.endswith("_rating_only_Books"):
            return _reviews_frame()
        raise AssertionError(f"Unexpected Amazon 2023 subset name: {subset_name}")

    def fake_huggingface(dataset_id: str, subset_name: str, *, split: str, cache_dir: str, trust_remote_code: bool) -> Any:
        assert dataset_id == amazon2023_module.AMAZON2023_DATASET_ID
        assert split == "full" and trust_remote_code is True and cache_dir.endswith("amazon2023")
        calls.append(("huggingface", subset_name))
        return resolve_subset(subset_name)

    def fake_modelscope(dataset_id: str, subset_name: str, *, split: str, trust_remote_code: bool) -> Any:
        assert dataset_id == amazon2023_module.AMAZON2023_DATASET_ID
        assert split == "full" and trust_remote_code is True
        calls.append(("modelscope", subset_name))
        return resolve_subset(subset_name)

    monkeypatch.setattr(amazon2023_module, "load_huggingface_dataset", fake_huggingface)
    monkeypatch.setattr(amazon2023_module, "load_modelscope_dataset", fake_modelscope)
    return calls


def _build_config(
    root: Path,
    *,
    download_source: str = "huggingface",
    metadata_mode: str = "sentence",
    kcore: str = "full",
    **overrides: Any,
) -> Amazon2023RetrievalConfig:
    return Amazon2023RetrievalConfig(
        download_dir=str(root / "raw"),
        processed_dir=str(root / "processed"),
        category="Books",
        kcore=kcore,  # type: ignore[arg-type]
        metadata_mode=metadata_mode,  # type: ignore[arg-type]
        download_source=download_source,  # type: ignore[arg-type]
        split=SplitConfig(
            strategy="leave_one_out",
            order="chronological",
            per_user=True,
            valid_holdout_num=1,
            test_holdout_num=1,
        ),
        **overrides,
    )


@pytest.mark.parametrize(("download_source", "kcore"), [("huggingface", "full"), ("modelscope", "5core")])
def test_parser_writes_raw_and_parsed_caches(
    monkeypatch: pytest.MonkeyPatch,
    download_source: str,
    kcore: str,
    tmp_path: Path,
) -> None:
    calls = _install_fake_remote_loaders(monkeypatch)
    parser = Amazon2023RetrievalParser(_build_config(tmp_path, download_source=download_source, kcore=kcore))

    parsed = parser.parse()

    assert calls == [(download_source, f"{kcore}_rating_only_Books"), (download_source, "raw_meta_Books")]
    assert len(parsed.interactions) == 6
    assert parser._raw_reviews_path().exists()
    assert parser._raw_metadata_path().exists()
    assert parser._interactions_path().exists()


def test_parser_reuses_and_refreshes_parsed_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _install_fake_remote_loaders(monkeypatch)
    parser = Amazon2023RetrievalParser(_build_config(tmp_path, download_source="huggingface"))
    first = parser.parse()
    assert len(calls) == 2

    monkeypatch.setattr(
        Amazon2023RetrievalParser,
        "_build_parsed_data",
        lambda self: (_ for _ in ()).throw(AssertionError("should reuse parsed cache")),
    )
    second = parser.parse()
    first_inter = first.interactions.copy()
    second_inter = second.interactions.copy()
    first_inter[LABEL] = pd.to_numeric(first_inter[LABEL], errors="coerce")
    second_inter[LABEL] = pd.to_numeric(second_inter[LABEL], errors="coerce")
    pd.testing.assert_frame_equal(second_inter, first_inter, check_dtype=False)

    # refresh_cache=True triggers a fresh download and rebuild.
    monkeypatch.undo()
    calls = _install_fake_remote_loaders(monkeypatch)
    Amazon2023RetrievalParser(_build_config(tmp_path, download_source="huggingface", refresh_cache=True)).parse()
    assert len(calls) == 2


def test_parser_sentence_fields_and_none_metadata_modes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _install_fake_remote_loaders(monkeypatch)

    sentence = Amazon2023RetrievalParser(_build_config(tmp_path, metadata_mode="sentence")).parse()
    assert sentence.interactions[[USER_ID, ITEM_ID]].to_records(index=False).tolist() == [
        ("u1", "A"), ("u1", "B"), ("u1", "C"), ("u2", "B"), ("u2", "D"), ("u2", "E"),
    ]
    meta_a = sentence.item_table.loc[sentence.item_table[ITEM_ID] == "A", "metadata_text"].item()
    assert "<b>" not in meta_a and "Alpha Pi" in meta_a and "Line1 Line2" in meta_a

    fields = Amazon2023RetrievalParser(_build_config(tmp_path, metadata_mode="fields")).parse()
    item_a = fields.item_table.loc[fields.item_table[ITEM_ID] == "A"].iloc[0].to_dict()
    assert item_a["title"] == "Alpha Pi."
    assert "Books, Fiction." in item_a["description"]
    assert "Fast, Light." in item_a["description"]
    assert "Line1 Line2." in item_a["description"]

    calls.clear()
    none_parsed = Amazon2023RetrievalParser(_build_config(tmp_path / "none_run", metadata_mode="none")).parse()
    assert calls == [("huggingface", "full_rating_only_Books")]
    assert "metadata_text" not in none_parsed.item_table.columns


def test_dataset_to_frame_supports_pandas_hf_modelscope_and_validates_columns() -> None:
    df = pd.DataFrame([{"a": 1, "b": 2, "extra": 3}])

    class _ToPandasAdapter:
        def to_pandas(self):
            return df

    class _ToHFAdapter:
        def to_hf_dataset(self):
            return _ToPandasAdapter()

    for source in (df, _ToPandasAdapter(), _ToHFAdapter(), [{"a": 1, "b": 2}]):
        out = amazon2023_utils.dataset_to_frame(source, ("a", "b"))
        assert list(out.columns) == ["a", "b"]
        assert out.iloc[0].to_dict() == {"a": 1, "b": 2}

    with pytest.raises(ValueError, match="missing columns"):
        amazon2023_utils.dataset_to_frame(df, ("a", "missing_col"))


@pytest.mark.parametrize(
    ("category", "kcore", "match"),
    [("NotARealCategory", "full", "not available"), ("Appliances", "5core", "does not provide 5-core")],
)
def test_invalid_source_config_raises(category: str, kcore: str, match: str, tmp_path: Path) -> None:
    parser = Amazon2023RetrievalParser(
        Amazon2023RetrievalConfig(
            category=category,
            kcore=kcore,  # type: ignore[arg-type]
            metadata_mode="none",
            download_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed"),
        )
    )
    with pytest.raises(ValueError, match=match):
        parser.parse()


@pytest.mark.parametrize(
    ("loader", "missing_prefix", "match"),
    [
        ("load_huggingface_dataset", "datasets", r"recbole3\[huggingface\]"),
        ("load_modelscope_dataset", "modelscope", r"recbole3\[modelscope\]"),
    ],
)
def test_missing_optional_dependency_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
    loader: str,
    missing_prefix: str,
    match: str,
) -> None:
    original_import = builtins.__import__

    def fake_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
        if name == missing_prefix or name.startswith(f"{missing_prefix}."):
            raise ModuleNotFoundError(f"No module named '{name}'")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ModuleNotFoundError, match=match):
        if loader == "load_huggingface_dataset":
            amazon2023_module.load_huggingface_dataset(
                amazon2023_module.AMAZON2023_DATASET_ID,
                "full_rating_only_Books",
                split="full",
                cache_dir="cache",
                trust_remote_code=True,
            )
        else:
            amazon2023_module.load_modelscope_dataset(
                amazon2023_module.AMAZON2023_DATASET_ID,
                "full_rating_only_Books",
                split="full",
                trust_remote_code=True,
            )


def test_prepare_and_run_experiment_support_amazon2023(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stub_tables: None,
) -> None:
    _install_fake_remote_loaders(monkeypatch)
    assert get_dataset_spec("amazon2023_retrieval").dataset_cls is Amazon2023RetrievalDataset

    prepared = Amazon2023RetrievalDataset(
        _build_config(tmp_path, download_source="huggingface", metadata_mode="none")
    ).prepare(eval_config=full_eval_config())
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
        dataset_name="amazon2023_retrieval",
        model_name="stub_model",
        dataset_yaml="\n".join(
            [
                "name: amazon2023_retrieval",
                "category: Books",
                "kcore: full",
                "metadata_mode: none",
                "download_source: huggingface",
                f"download_dir: {(tmp_path / 'raw').as_posix()}",
                f"processed_dir: {(tmp_path / 'processed').as_posix()}",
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
