from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

import recbole3.dataset.candidates as candidates_module
from recbole3.dataset import CANDIDATE_ITEM_IDS, SEEN_ITEM_IDS
from recbole3.dataset.candidates import (
    BM25CandidateGenerator,
    BM25Model,
    ModelBackboneCandidateGenerator,
    RandomCandidateGenerator,
    build_candidate_frames,
)
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.trainer import CheckpointConfig
from tests.stubs import (
    StubDataset,
    StubDatasetConfig,
    StubModelConfig,
    StubTrainerConfig,
    full_eval_config,
)


@dataclass
class _CandidateTestConfig:
    candidate_source: str = "random"
    backbone_topk: int = 4
    recall_budget: int = 3
    candidate_seed: int = 7
    candidate_cache_dir: str = ""
    candidate_file_dir: str = ""
    refresh_candidate_cache: bool = False
    use_candidate_file: bool = False
    selected_user_count: int = -1
    bm25_item_text_field: str = "title"
    bm25_fallback_text_field: str | None = "metadata_text"
    backbone_checkpoint_path: str | None = None
    backbone_model: dict[str, Any] = field(default_factory=dict)
    backbone_trainer: dict[str, Any] = field(default_factory=dict)


def _make_cfg(tmp_path: Path, **overrides: Any) -> _CandidateTestConfig:
    kwargs: dict[str, Any] = dict(
        candidate_cache_dir=str(tmp_path / "cache"),
        candidate_file_dir=str(tmp_path / "files"),
    )
    kwargs.update(overrides)
    return _CandidateTestConfig(**kwargs)


def test_bm25_model_ranks_matching_docs_excludes_forbidden_and_falls_back() -> None:
    # 6 docs so terms appearing in 2 docs have strictly positive BM25 IDF (log((6-2+0.5)/(2+0.5)) > 0).
    corpus = [
        ["red", "apple", "sweet"],
        ["blue", "ocean", "deep"],
        ["red", "cherry", "sweet"],
        ["green", "forest"],
        ["yellow", "desert", "dry"],
        ["silver", "mountain", "peak"],
    ]
    bm25 = BM25Model(corpus)

    # Query matches doc 0 and doc 2; forbidding doc 0 puts doc 2 first, then fills from non-forbidden fallback docs.
    forbidden = np.array([True, False, False, False, False, False], dtype=bool)
    ranked = bm25.get_topk_item_ids(["red", "sweet"], forbidden_mask=forbidden, limit=3)
    assert ranked[0] == 2
    assert len(ranked) == 3
    assert 0 not in ranked
    assert len(set(ranked)) == 3

    assert bm25.get_topk_item_ids(["red"], forbidden_mask=forbidden, limit=0) == []


def test_random_candidate_generator_caches_reuses_external_file_and_subsets_users(tmp_path: Path) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    cfg = _make_cfg(tmp_path, candidate_source="random", backbone_topk=4, use_candidate_file=True)

    valid_frame, test_frame = build_candidate_frames(
        prepared,
        model_config=cfg,
        runtime_cfg=None,
        dataset_cfg=OmegaConf.create({}),
        trainer_cfg=OmegaConf.create({}),
    )
    assert len(valid_frame) == 2 and len(test_frame) == 2
    for row in test_frame.to_dict("records"):
        assert len(row[CANDIDATE_ITEM_IDS]) == 4
        assert set(row[CANDIDATE_ITEM_IDS]).isdisjoint(set(row[SEEN_ITEM_IDS]))

    # Second run reuses external candidate file without regenerating.
    gen_reuse = RandomCandidateGenerator(
        prepared,
        model_config=cfg,
        runtime_cfg=None,
        dataset_cfg=OmegaConf.create({}),
        trainer_cfg=OmegaConf.create({}),
    )
    gen_reuse._generate_candidates = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit external file"))  # type: ignore[method-assign]
    reused = gen_reuse.build_split_frame("test")
    assert reused[CANDIDATE_ITEM_IDS].tolist() == test_frame[CANDIDATE_ITEM_IDS].tolist()

    # selected_user_count=1 subsets cleanly; selected_user_count=0 raises.
    subset_gen = RandomCandidateGenerator(
        prepared,
        model_config=_make_cfg(tmp_path, selected_user_count=1),
        runtime_cfg=None,
        dataset_cfg=OmegaConf.create({}),
        trainer_cfg=OmegaConf.create({}),
    )
    assert len(subset_gen.build_split_frame("test")) == 1

    with pytest.raises(ValueError, match="selected_user_count"):
        RandomCandidateGenerator(
            prepared,
            model_config=_make_cfg(tmp_path, selected_user_count=0),
            runtime_cfg=None,
            dataset_cfg=OmegaConf.create({}),
            trainer_cfg=OmegaConf.create({}),
        )

    # Requesting more candidates than unmasked items raises ValueError.
    with pytest.raises(ValueError, match="unmasked items"):
        RandomCandidateGenerator(
            prepared,
            model_config=_make_cfg(tmp_path, backbone_topk=7),
            runtime_cfg=None,
            dataset_cfg=OmegaConf.create({}),
            trainer_cfg=OmegaConf.create({}),
        ).build_split_frame("test")


def test_bm25_candidate_generator_prefers_overlapping_items_and_excludes_seen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    monkeypatch.setattr(
        BM25CandidateGenerator,
        "_load_segment_text",
        staticmethod(lambda texts: [str(text).lower().split() for text in texts]),
    )

    valid_frame, test_frame = build_candidate_frames(
        prepared,
        model_config=_make_cfg(tmp_path, candidate_source="bm25", backbone_topk=4),
        runtime_cfg=None,
        dataset_cfg=OmegaConf.create({}),
        trainer_cfg=OmegaConf.create({}),
    )
    assert len(valid_frame) == 2 and len(test_frame) == 2
    # User 0's test seen_item_ids are (0, 1, 2) where item 2 is "Charlie Harbor"; item 6 is "Harbor Night" -> must rank first!
    user0_cands = test_frame.iloc[0][CANDIDATE_ITEM_IDS]
    assert user0_cands[0] == 6
    assert set(user0_cands).isdisjoint(set(test_frame.iloc[0][SEEN_ITEM_IDS]))


def test_model_backbone_candidate_generator_auto_trains_and_predicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_tables: None,
) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())

    def fake_load_defaults(*, backbone_name, model_config_cls, trainer_config_cls, model_overrides, trainer_overrides):
        del backbone_name, model_config_cls, trainer_config_cls, model_overrides, trainer_overrides
        return (
            StubModelConfig(name="stub_model_with_data"),
            StubTrainerConfig(
                batch_size=2,
                shuffle=False,
                max_epochs=1,
                monitor="recall@3",
                checkpoint=CheckpointConfig(save_best=True, save_last=True),
                eval=EvalConfig(protocol="full", exclude_history=True, metrics=(MetricSpec(name="recall", ks=(3,)),)),
            ),
        )

    monkeypatch.setattr(candidates_module, "_load_backbone_defaults", fake_load_defaults)

    gen = ModelBackboneCandidateGenerator(
        prepared,
        model_config=_make_cfg(tmp_path, candidate_source="stub_model_with_data", backbone_topk=4),
        runtime_cfg=None,
        dataset_cfg=OmegaConf.create({}),
        trainer_cfg=OmegaConf.create({}),
    )
    test_frame = gen.build_split_frame("test")
    assert len(test_frame) == 2
    assert all(len(cands) == 4 for cands in test_frame[CANDIDATE_ITEM_IDS].tolist())
    assert gen._checkpoint_path is not None and gen._checkpoint_path.exists()
