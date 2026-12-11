from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from recbole3.dataset import AvazuCTRConfig, AvazuCTRDataset, AvazuCTRParser, LABEL, get_dataset_spec
from recbole3.dataset.avazu.utils import AVAZU_FEATURE_COLUMNS, AVAZU_NUM_FEATURES, hash_feature
from recbole3.model import RankMixerConfig, RankMixerModel
from tests.stubs import full_eval_config, labeled_eval_config


def _write_avazu_csv(path: Path, rows: int, *, seed_offset: int = 0) -> None:
    records = []
    for i in range(rows):
        row = {"label": float(i % 2)}
        for f in range(1, AVAZU_NUM_FEATURES + 1):
            row[f"feat_{f}"] = (i + seed_offset) * 10 + f
        records.append(row)
    pd.DataFrame(records).to_csv(path, index=False)


def _make_avazu_config(tmp_path: Path, *, hash_size: int = 128, refresh_cache: bool = False) -> AvazuCTRConfig:
    train_csv = tmp_path / "train.csv"
    valid_csv = tmp_path / "valid.csv"
    test_csv = tmp_path / "test.csv"
    if not train_csv.exists():
        _write_avazu_csv(train_csv, 4, seed_offset=0)
        _write_avazu_csv(valid_csv, 2, seed_offset=10)
        _write_avazu_csv(test_csv, 2, seed_offset=20)
    return AvazuCTRConfig(
        train_path=str(train_csv),
        valid_path=str(valid_csv),
        test_path=str(test_csv),
        processed_dir=str(tmp_path / "processed"),
        hash_size=hash_size,
        refresh_cache=refresh_cache,
    )


def test_avazu_hash_feature_is_deterministic_and_bounded() -> None:
    h1 = hash_feature(field_id=3, value="42", hash_size=100)
    h2 = hash_feature(field_id=3, value="42", hash_size=100)
    h_other = hash_feature(field_id=4, value="42", hash_size=100)
    assert h1 == h2
    assert 0 <= h1 < 100
    assert h1 != h_other


def test_avazu_parser_and_dataset_prepare_cache_and_rankmixer_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_dataset_spec("avazu_ctr")
    assert (spec.dataset_cls, spec.config_cls) == (AvazuCTRDataset, AvazuCTRConfig)

    cfg = _make_avazu_config(tmp_path, hash_size=128)
    prepared = AvazuCTRDataset(cfg).prepare(eval_config=labeled_eval_config())

    assert len(prepared.get_train_dataset()) == 4
    assert len(prepared.get_eval_dataset("valid")) == 2
    assert len(prepared.get_eval_dataset("test")) == 2
    train_frame = prepared.get_train_dataset().frame
    assert set(AVAZU_FEATURE_COLUMNS).issubset(train_frame.columns)
    assert LABEL in train_frame.columns
    for col in AVAZU_FEATURE_COLUMNS:
        assert train_frame[col].between(0, 127).all()

    # Cache reuse skips _build_parsed_data; refresh_cache=True rebuilds it.
    monkeypatch.setattr(
        AvazuCTRParser,
        "_build_parsed_data",
        lambda self: (_ for _ in ()).throw(AssertionError("should reuse parsed cache")),
    )
    reused = AvazuCTRParser(cfg).parse()
    assert len(reused.interactions) == 8

    monkeypatch.undo()
    rebuilt = {"called": False}
    orig_build = AvazuCTRParser._build_parsed_data

    def track_build(self):
        rebuilt["called"] = True
        return orig_build(self)

    monkeypatch.setattr(AvazuCTRParser, "_build_parsed_data", track_build)
    AvazuCTRParser(_make_avazu_config(tmp_path, hash_size=128, refresh_cache=True)).parse()
    assert rebuilt["called"] is True

    # Verify prepared AvazuCTRDataset feeds directly into RankMixerModel.
    rm_cfg = RankMixerConfig(
        num_features=AVAZU_NUM_FEATURES,
        hash_size=128,
        embedding_dim=4,
        dim_multiplier=1,
        num_layers=1,
        num_heads=2,
        ffn_multiplier=1,
        mix_hidden_dims=(8,),
        dropout=0.0,
    )
    model = RankMixerModel(rm_cfg)
    batch = model.build_train_collator(prepared)(train_frame)
    outputs = model.forward(batch)
    assert outputs["logits"].shape == (4,)


def test_avazu_validation_errors(tmp_path: Path) -> None:
    cfg = _make_avazu_config(tmp_path)
    with pytest.raises(ValueError, match="only supports labeled evaluation"):
        AvazuCTRDataset(cfg).prepare(eval_config=full_eval_config())

    with pytest.raises(FileNotFoundError, match="not found"):
        AvazuCTRParser(
            AvazuCTRConfig(
                train_path=str(tmp_path / "missing.csv"),
                valid_path=str(tmp_path / "valid.csv"),
                test_path=str(tmp_path / "test.csv"),
                processed_dir=str(tmp_path / "p1"),
            )
        ).parse()

    bad_ext = tmp_path / "train.tsv"
    bad_ext.write_text("label\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a CSV"):
        AvazuCTRParser(
            AvazuCTRConfig(
                train_path=str(bad_ext),
                valid_path=str(tmp_path / "valid.csv"),
                test_path=str(tmp_path / "test.csv"),
                processed_dir=str(tmp_path / "p2"),
            )
        ).parse()

    bad_cols = tmp_path / "bad_cols.csv"
    pd.DataFrame([{"label": 1, "feat_1": 0}]).to_csv(bad_cols, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        AvazuCTRParser(
            AvazuCTRConfig(
                train_path=str(bad_cols),
                valid_path=str(tmp_path / "valid.csv"),
                test_path=str(tmp_path / "test.csv"),
                processed_dir=str(tmp_path / "p3"),
            )
        ).parse()
