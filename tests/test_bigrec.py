"""Offline unit and integration tests for the BIGRec model, trainer, and pipeline."""

from __future__ import annotations

import json
import os
import subprocess as sp
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from recbole3.dataset import DATASET_TABLE, DatasetSpec, ITEM_ID, SEEN_ITEM_IDS, USER_ID
from recbole3.evaluation import EvalConfig
from recbole3.evaluation.metric import RetrievalEvalData
from recbole3.model import MODEL_TABLE, get_model_spec
from recbole3.model.bigrec.config import BIGRecConfig
from recbole3.model.bigrec.data import (
    BIGRecModelDataset,
    BIGRecSFTDataset,
    _PROMPT_PREAMBLE,
    batchify,
    build_eval_prompts,
    build_input_block,
    build_instruction,
    build_item_text_lookup,
    build_prompt,
    select_sft_training_records,
)
from recbole3.model.bigrec.vllm_offline import _extract_top1_text
from recbole3.model.sequential import HISTORY_ITEM_IDS, SequentialModelConfig
from recbole3.utils import LazyImport
from tests.stubs import StubDataset, StubDatasetConfig


def _import_bigrec_trainer():
    pytest.importorskip("transformers")
    pytest.importorskip("tqdm")
    from recbole3.model.bigrec.trainer import BIGRecTrainer

    return BIGRecTrainer


def _prepare_bigrec_data(
    *,
    history_max_length: int | None = None,
    eval_protocol: str = "full",
) -> tuple[BIGRecModelDataset, BIGRecConfig]:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=EvalConfig(protocol=eval_protocol))
    cfg = BIGRecConfig(history_max_length=history_max_length, eval_protocol=eval_protocol)
    return BIGRecModelDataset.from_task_dataset(prepared, model_config=cfg), cfg


class _BatchEncodingMock(dict):
    def to(self, device: Any) -> _BatchEncodingMock:
        return _BatchEncodingMock({k: v.to(device) for k, v in self.items()})


class _MockTokenizer:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token = "</s>"
        self.eos_token_id = 2
        self.padding_side = "right"
        self.truncation_side = "right"

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        del add_special_tokens, truncation
        ids = [ord(c) % 30 + 3 for c in text]
        return ids[:max_length] if max_length is not None else ids

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return ["<tok>"] * len(ids)

    def save_pretrained(self, path: str) -> None:
        pass

    def batch_decode(self, sequences: Any, **kwargs: Any) -> list[str]:
        del kwargs
        return [f'"MockTitle{i}"' for i, _ in enumerate(sequences)]

    def __call__(self, texts: str | list[str], *, max_length: int | None = None, **kwargs: Any) -> _BatchEncodingMock:
        del kwargs
        if isinstance(texts, str):
            texts = [texts]
        cap = min(max_length or 32, 32)
        return _BatchEncodingMock(
            {
                "input_ids": torch.zeros(len(texts), cap, dtype=torch.long),
                "attention_mask": torch.ones(len(texts), cap, dtype=torch.long),
            }
        )


class _FakeOutput:
    def __init__(self, B: int, seq_len: int, H: int = 4) -> None:
        hidden = torch.randn(B, seq_len, H)
        self.last_hidden_state = hidden
        self.hidden_states = (hidden,) * 3


class _FakeModel(nn.Module):
    H: int = 4

    def __init__(self) -> None:
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))

    def eval(self) -> _FakeModel:
        return self

    def forward(self, **kwargs: Any) -> _FakeOutput:
        B, seq_len = kwargs["input_ids"].shape
        return _FakeOutput(B, seq_len, self.H)

    def generate(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del attention_mask, kwargs
        return torch.cat([input_ids, torch.zeros(input_ids.shape[0], 5, dtype=torch.long)], dim=1)


def _capture_fit_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg: BIGRecConfig,
    *,
    data: BIGRecModelDataset | None = None,
) -> tuple[dict[str, Any], dict[str, Any], MagicMock, list[str], list[str]]:
    """Run BIGRecTrainer.fit() with mocked HFTrainer, tokenizer, and model (CPU-safe)."""
    BIGRecTrainer = _import_bigrec_trainer()
    if data is None:
        data, _ = _prepare_bigrec_data(history_max_length=cfg.history_max_length)
    trainer = BIGRecTrainer(cfg)
    tok = _MockTokenizer()
    tok_save_calls: list[str] = []
    padding_sides: list[str] = []
    tok.save_pretrained = lambda path: tok_save_calls.append(str(path))  # type: ignore[method-assign]

    def _load_tokenizer(*args: Any, **kwargs: Any) -> _MockTokenizer:
        side = str(kwargs.get("padding_side", "left"))
        padding_sides.append(side)
        tok.padding_side = side
        return tok

    monkeypatch.setattr(trainer, "_load_tokenizer", _load_tokenizer)
    monkeypatch.setattr(trainer, "_load_model", lambda *a, **kw: _FakeModel())

    captured: dict[str, Any] = {}
    mock_hf = MagicMock()

    def _capture(**kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return mock_hf

    with patch("recbole3.model.bigrec.trainer.HFTrainer", side_effect=_capture):
        result = trainer.fit(data, output_dir=str(tmp_path))
    return result, captured, mock_hf, tok_save_calls, padding_sides


# ── 1. Config & Registration ───────────────────────────────────────────────────


def test_bigrec_config_defaults_overrides_and_registration() -> None:
    cfg = BIGRecConfig()
    assert issubclass(BIGRecConfig, SequentialModelConfig)
    assert (cfg.name, cfg.domain, cfg.history_max_length, cfg.eval_protocol, cfg.exclude_history) == (
        "bigrec",
        "product",
        20,
        "sampled",
        False,
    )
    assert (cfg.use_lora, cfg.lora_r, cfg.lora_alpha, cfg.lora_target_modules) == (True, 8, 16, ("q_proj", "v_proj"))
    assert (cfg.eval_topk, cfg.eval_metrics, cfg.checkpoint_path, cfg.pipeline_stage) == (
        (1, 5, 10, 20),
        ("recall", "ndcg"),
        None,
        "training",
    )
    assert (cfg.train_on_inputs, cfg.embedding_use_base_model, cfg.grounding_gamma_search, cfg.grounding_gamma_search_values) == (
        True,
        True,
        False,
        (),
    )
    assert cfg.learning_rate == pytest.approx(3e-4)
    assert (cfg.warmup_steps, cfg.warmup_ratio, cfg.fp16, cfg.bf16, cfg.optim) == (20, 0.0, True, False, "adamw_torch")
    assert (cfg.save_total_limit, cfg.load_best_model_at_end, cfg.save_strategy, cfg.early_stopping_patience, cfg.max_steps) == (
        1,
        True,
        "epoch",
        5,
        500,
    )
    assert (cfg.vllm_conda_env, cfg.vllm_device_id, cfg.vllm_tensor_parallel_size) == ("", 0, 1)
    assert cfg.vllm_gpu_memory_utilization == pytest.approx(0.9)

    custom = BIGRecConfig(domain="movie", lora_r=16, warmup_steps=None, warmup_ratio=0.05, fp16=False, max_steps=-1)
    assert (custom.domain, custom.lora_r, custom.warmup_steps, custom.fp16, custom.max_steps) == ("movie", 16, None, False, -1)

    assert "bigrec" in MODEL_TABLE
    spec = get_model_spec("bigrec")
    assert spec.config_cls is BIGRecConfig
    assert isinstance(spec.pipeline_cls, LazyImport)
    if pytest.importorskip("transformers") is not None:
        from recbole3.model.bigrec.pipeline import BIGRecPipeline

        assert spec.pipeline_cls.resolve() is BIGRecPipeline


# ── 2. Prompts, Data, Lookup, SFT, batchify ───────────────────────────────────


@pytest.mark.parametrize(
    ("domain", "expected_item", "expected_action"),
    [
        ("movie", "movie", "watched"),
        ("product", "product", "purchased"),
        ("item", "item", "interacted with"),
        ("unknown_xyz", "item", "interacted with"),
    ],
)
def test_prompt_utilities_domains_and_structure(domain: str, expected_item: str, expected_action: str) -> None:
    inst = build_instruction(domain)
    assert expected_item in inst and expected_action in inst and "a list of" in inst and "please recommend" in inst

    block = build_input_block(domain, ["Alpha", "Beta"])
    assert '"Alpha"' in block and '"Beta"' in block
    assert "before:" in build_input_block(domain, [])

    full_prompt = build_prompt(domain, ["Alpha", "Beta"], include_response_prefix=True)
    assert _PROMPT_PREAMBLE in full_prompt and "### Instruction:\n" in full_prompt and "### Input:\n" in full_prompt and "### Response:\n" in full_prompt
    assert "### Response:" not in build_prompt(domain, ["Alpha"], include_response_prefix=False)


def test_model_dataset_histories_title_filtering_and_lookup() -> None:
    data, cfg = _prepare_bigrec_data(history_max_length=2, eval_protocol="full")
    train_df = data.get_train_dataset().frame
    valid_df = data.get_eval_dataset("valid").frame
    test_df = data.get_eval_dataset("test").frame

    assert all(HISTORY_ITEM_IDS in df.columns for df in (train_df, valid_df, test_df))
    assert SEEN_ITEM_IDS in valid_df.columns
    assert train_df.groupby(USER_ID).first()[HISTORY_ITEM_IDS].tolist() == [(), ()]
    assert train_df[train_df[USER_ID] == 0].reset_index(drop=True).loc[1, HISTORY_ITEM_IDS] == (0,)
    assert valid_df[valid_df[USER_ID] == 0].iloc[0][HISTORY_ITEM_IDS] == (0, 1)
    assert all(len(h) <= 2 for h in test_df[HISTORY_ITEM_IDS].tolist())

    # Title filtering compacts item IDs and drops empty/null titles.
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=EvalConfig(protocol="full"))
    prepared._item_table.loc[prepared._item_table[ITEM_ID] == 1, "title"] = ""
    prepared._item_table.loc[prepared._item_table[ITEM_ID] == 6, "title"] = None
    filtered = BIGRecModelDataset.from_task_dataset(prepared, model_config=BIGRecConfig(eval_protocol="full"))
    assert filtered.get_num_items() == 6
    assert filtered.get_item_table()[ITEM_ID].tolist() == list(range(6))
    assert {"Bravo Tales", "Harbor Night"}.isdisjoint(set(filtered.get_item_table()["title"]))

    lookup = build_item_text_lookup(filtered, cfg)
    assert len(lookup) == 6 and all(isinstance(t, str) and t for t in lookup)

    with pytest.raises(ValueError, match="missing column 'nonexistent'"):
        build_item_text_lookup(data, BIGRecConfig(item_text_field="nonexistent"))
    data._item_table.loc[data._item_table[ITEM_ID] == 0, "title"] = ""
    with pytest.raises(ValueError, match="non-empty item titles"):
        build_item_text_lookup(data, BIGRecConfig(item_text_field="title"))


def test_sft_dataset_supervision_modes_truncation_and_record_selection() -> None:
    data, _ = _prepare_bigrec_data(history_max_length=10)
    lookup = build_item_text_lookup(data, BIGRecConfig())
    # Give records histories longer than 1 so truncation strictly shortens prompts!
    rich_records = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 3, HISTORY_ITEM_IDS: (0, 1, 2)},
            {USER_ID: 1, ITEM_ID: 7, HISTORY_ITEM_IDS: (4, 5, 6)},
        ]
    )

    masked_ds = BIGRecSFTDataset(
        records=rich_records,
        tokenizer=_MockTokenizer(),
        item_text_lookup=lookup,
        config=BIGRecConfig(history_max_length=3, max_input_length=512, max_new_tokens=64, train_on_inputs=False),
    )
    trunc_ds = BIGRecSFTDataset(
        records=rich_records,
        tokenizer=_MockTokenizer(),
        item_text_lookup=lookup,
        config=BIGRecConfig(history_max_length=3, max_input_length=12, max_new_tokens=4, train_on_inputs=True),
    )
    full_ds = BIGRecSFTDataset(
        records=rich_records,
        tokenizer=_MockTokenizer(),
        item_text_lookup=lookup,
        config=BIGRecConfig(history_max_length=3, max_input_length=512, max_new_tokens=64, train_on_inputs=True),
    )
    short_ds = BIGRecSFTDataset(
        records=rich_records,
        tokenizer=_MockTokenizer(),
        item_text_lookup=lookup,
        config=BIGRecConfig(history_max_length=1, max_input_length=512, max_new_tokens=64, train_on_inputs=True),
    )

    assert len(masked_ds) == 2
    for i in range(len(masked_ds)):
        s = masked_ds[i]
        assert len(s["input_ids"]) == len(s["labels"]) <= 576
        assert -100 in s["labels"] and any(lbl != -100 for lbl in s["labels"])
        assert len(trunc_ds[i]["input_ids"]) <= 16
        fs = full_ds[i]
        assert -100 not in fs["labels"] and fs["labels"] == fs["input_ids"]
        # Strictly fewer tokens when history_max_length=1 vs 3!
        assert len(short_ds[i]["input_ids"]) < len(fs["input_ids"])

    # Eval prompt truncation check with non-trivial history length (test split has 3 seen items)
    test_frame = data.get_eval_dataset("test").frame
    short_prompts = build_eval_prompts(test_frame, lookup, BIGRecConfig(domain="movie", history_max_length=1))
    long_prompts = build_eval_prompts(test_frame, lookup, BIGRecConfig(domain="movie", history_max_length=10))
    assert len(short_prompts) == len(test_frame)
    assert all("### Response:\n" in p and "movie" in p.lower() for p in short_prompts)
    assert all(len(sp_str) < len(lp_str) for sp_str, lp_str in zip(short_prompts, long_prompts, strict=True))

    # select_sft_training_records: full sliding windows + longest row for short users
    records = pd.DataFrame(
        {
            USER_ID: [0, 0, 0, 0, 1, 1],
            ITEM_ID: [0, 1, 2, 3, 4, 5],
            HISTORY_ITEM_IDS: [(), (0,), (0, 1), (1, 2), (), (4,)],
        }
    )
    selected = select_sft_training_records(records, history_max_length=2)
    assert selected[[USER_ID, ITEM_ID]].to_dict("records") == [
        {USER_ID: 0, ITEM_ID: 2},
        {USER_ID: 0, ITEM_ID: 3},
        {USER_ID: 1, ITEM_ID: 5},
    ]
    assert selected[HISTORY_ITEM_IDS].map(len).tolist() == [2, 2, 1]


@pytest.mark.parametrize(
    ("items", "size", "expected"),
    [
        ([1, 2, 3, 4], 2, [[1, 2], [3, 4]]),
        ([1, 2, 3, 4, 5], 3, [[1, 2, 3], [4, 5]]),
        ([1, 2], 10, [[1, 2]]),
        ([], 4, []),
        ([10, 20, 30], 1, [[10], [20], [30]]),
    ],
)
def test_batchify(items: list[int], size: int, expected: list[list[int]]) -> None:
    assert list(batchify(items, size)) == expected


# ── 3. Metrics, Embeddings, Ranking, & History Exclusion ──────────────────────


def test_compute_metrics_and_embedding_extraction_and_cache(tmp_path: Path) -> None:
    BIGRecTrainer = _import_bigrec_trainer()
    trainer = BIGRecTrainer(BIGRecConfig(eval_topk=(1, 3), eval_metrics=("recall", "ndcg", "unknown_metric")))

    perfect = RetrievalEvalData(
        pred_item_ids=np.array([[10, 7, 3], [0, 1, 2]]),
        target_item_ids=np.array([[7], [0]]),
        target_mask=np.array([[True], [True]]),
    )
    res = trainer._compute_metrics(perfect)
    assert res["recall@1"] == pytest.approx(0.5)
    assert res["recall@3"] == pytest.approx(1.0)
    assert res["ndcg@3"] == pytest.approx(0.5 * (1.0 / np.log2(3.0) + 1.0))
    assert "unknown_metric@1" not in res

    tok = _MockTokenizer()
    tok.padding_side = "right"
    embs = trainer._extract_embeddings(_FakeModel(), tok, ["hello", "world", "rec"], batch_size=2, device=torch.device("cpu"))
    assert embs.shape == (3, _FakeModel.H) and embs.dtype == torch.float32 and tok.padding_side == "right"

    cache_path = str(tmp_path / "item_embs.pt")
    saved = trainer._precompute_item_embeddings(_FakeModel(), _MockTokenizer(), ["a", "b", "c"], cache_path, torch.device("cpu"))
    assert os.path.isfile(cache_path) and saved.shape == (3, _FakeModel.H)

    with patch.object(trainer, "_extract_embeddings") as mock_extract:
        reloaded = trainer._precompute_item_embeddings(_FakeModel(), _MockTokenizer(), ["a", "b", "c"], cache_path, torch.device("cpu"))
        mock_extract.assert_not_called()
    assert reloaded.shape == saved.shape

    refresh_trainer = BIGRecTrainer(BIGRecConfig(embedding_batch_size=4, max_input_length=32, refresh_embedding_cache=True))
    with patch.object(refresh_trainer, "_extract_embeddings", wraps=refresh_trainer._extract_embeddings) as mock_wrap:
        refresh_trainer._precompute_item_embeddings(_FakeModel(), _MockTokenizer(), ["a", "b", "c"], cache_path, torch.device("cpu"))
        mock_wrap.assert_called_once()


def test_rank_from_texts_full_sampled_and_exclude_history(monkeypatch: pytest.MonkeyPatch) -> None:
    BIGRecTrainer = _import_bigrec_trainer()
    item_emb = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ]
    )

    # Full ranking selects nearest L2 item (item 2).
    full_trainer = BIGRecTrainer(BIGRecConfig(eval_topk=(1, 3), eval_metrics=("recall", "ndcg"), eval_protocol="full", eval_batch_size=1))
    monkeypatch.setattr(full_trainer, "_extract_embeddings", lambda m, t, texts, bs, dev: torch.tensor([[0.85, 0.15, 0.0, 0.0]] * len(texts)))
    res = full_trainer._rank_from_texts(_FakeModel(), _MockTokenizer(), item_emb, ["t"], [2], [None], None, torch.device("cpu"))
    assert res["recall@1"] == pytest.approx(1.0) and "ndcg@3" in res

    # Sampled ranking restricts to candidates.
    sampled_trainer = BIGRecTrainer(BIGRecConfig(eval_topk=(1,), eval_metrics=("recall",), eval_protocol="sampled", eval_batch_size=1))
    monkeypatch.setattr(sampled_trainer, "_extract_embeddings", lambda m, t, texts, bs, dev: torch.tensor([[0.48, 0.52, 0.0, 0.0]] * len(texts)))
    s_res = sampled_trainer._rank_from_texts(_FakeModel(), _MockTokenizer(), item_emb, ["t"], [3], [[1, 3]], None, torch.device("cpu"))
    assert s_res["recall@1"] == pytest.approx(1.0)

    # Exclude history masks nearest seen item (item 0 -> target item 1 wins).
    excl_trainer = BIGRecTrainer(BIGRecConfig(exclude_history=True, eval_protocol="full", eval_topk=(1,), eval_metrics=("recall",)))
    assert excl_trainer._collect_eval_exclusions(pd.DataFrame({SEEN_ITEM_IDS: [(1, 2), None, np.nan]})) == [[1, 2], [], []]
    assert excl_trainer._collect_eval_exclusions(pd.DataFrame({ITEM_ID: [1, 2]})) == [[], []]
    dist = torch.tensor([[0.0, 0.1, 0.2]])
    masked = excl_trainer._grounder().mask_history_items(dist, [[0, 1]])
    assert torch.isinf(masked[0, 0]) and torch.isinf(masked[0, 1]) and masked[0, 2] == pytest.approx(0.2)
    assert torch.equal(dist, torch.tensor([[0.0, 0.1, 0.2]]))  # non-mutating
    with pytest.raises(ValueError, match="row count"):
        excl_trainer._grounder().mask_history_items(torch.zeros(2, 3), [[0]])

    # Disabled or sampled mode leaves distance tensor untouched.
    assert BIGRecTrainer(BIGRecConfig(exclude_history=False, eval_protocol="full"))._grounder().mask_history_items(dist, [[0]]) is dist
    assert BIGRecTrainer(BIGRecConfig(exclude_history=True, eval_protocol="sampled"))._grounder().mask_history_items(dist, [[0]]) is dist

    monkeypatch.setattr(excl_trainer, "_extract_embeddings", lambda m, t, texts, bs, dev: torch.zeros(len(texts), 1))
    e_res = excl_trainer._rank_from_texts(
        _FakeModel(), _MockTokenizer(), torch.tensor([[0.0], [1.0], [2.0]]), ["g"], [1], [None], None, torch.device("cpu"), excluded_item_ids=[[0]]
    )
    assert e_res["recall@1"] == pytest.approx(1.0)


# ── 4. Grounding Weights (Eq. 3) & Gamma Search ───────────────────────────────


def test_grounding_weights_popularity_cf_and_gamma_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    BIGRecTrainer = _import_bigrec_trainer()

    # Eq. 3 math: gamma=0 returns min-max D_hat; zero weights are gamma-invariant; high weight promotes non-minimum items.
    dist = torch.tensor([[0.3, 0.5, 0.8]])
    assert torch.allclose(
        BIGRecTrainer._apply_grounding_weights(torch.tensor([[0.0, 1.0, 4.0]]), torch.tensor([0.0, 0.9, 0.5]), 0.0),
        torch.tensor([[0.0, 0.25, 1.0]]),
        atol=1e-4,
    )
    assert torch.allclose(
        BIGRecTrainer._apply_grounding_weights(dist, torch.zeros(3), 99.0),
        BIGRecTrainer._apply_grounding_weights(dist, torch.zeros(3), 0.0),
        atol=1e-5,
    )
    promoted = BIGRecTrainer._apply_grounding_weights(dist, torch.tensor([0.0, 0.0, 1.0]), 100.0)
    assert promoted[0, 2] < promoted[0, 1]

    # Non-uniform popularity counts: item 1 appears 3x, item 0 appears 1x, item 2 appears 0x -> exact weights [1/3, 1.0, 0.0].
    pop_data = types.SimpleNamespace(
        get_train_dataset=lambda: types.SimpleNamespace(frame=pd.DataFrame({ITEM_ID: [1, 1, 1, 0]})),
        get_num_items=lambda: 3,
    )
    pop_weights = BIGRecTrainer(BIGRecConfig())._compute_popularity_weights(pop_data, num_items=3)
    assert pop_weights.tolist() == pytest.approx([1.0 / 3.0, 1.0, 0.0], abs=1e-5)

    # CF weights: normalization, order preservation, uniform scores -> zeros, and error guards.
    cf_path = str(tmp_path / "cf.pt")
    torch.save(torch.tensor([1.0, 5.0, 3.0]), cf_path)
    cf_weights = BIGRecTrainer(BIGRecConfig(cf_score_path=cf_path))._load_cf_weights(3)
    assert cf_weights.tolist() == pytest.approx([0.0, 1.0, 0.5], abs=1e-5)

    uniform_path = str(tmp_path / "uniform.pt")
    torch.save(torch.ones(3) * 3.7, uniform_path)
    assert torch.all(BIGRecTrainer(BIGRecConfig(cf_score_path=uniform_path))._load_cf_weights(3) == 0.0)

    with pytest.raises(ValueError, match="does not match num_items"):
        BIGRecTrainer(BIGRecConfig(cf_score_path=cf_path))._load_cf_weights(5)
    with pytest.raises(FileNotFoundError):
        BIGRecTrainer(BIGRecConfig(cf_score_path="/nonexistent/cf.pt"))._load_cf_weights(3)
    with pytest.raises(FileNotFoundError):
        BIGRecTrainer(BIGRecConfig(cf_score_path=None))._load_cf_weights(3)

    # Mode dispatch (none, POPULARITY, cf, popularity+cf)
    assert BIGRecTrainer(BIGRecConfig(grounding_mode="none"))._build_grounding_weights(pop_data, 3) is None
    assert BIGRecTrainer(BIGRecConfig(grounding_mode="POPULARITY"))._build_grounding_weights(pop_data, 3).shape == (3,)
    assert BIGRecTrainer(BIGRecConfig(grounding_mode="cf", cf_score_path=cf_path))._build_grounding_weights(pop_data, 3).shape == (3,)
    comb = BIGRecTrainer(BIGRecConfig(grounding_mode="popularity+cf", cf_score_path=cf_path))._build_grounding_weights(pop_data, 3)
    assert comb.min().item() == pytest.approx(0.0, abs=1e-5) and comb.max().item() == pytest.approx(1.0, abs=1e-5)

    # Default gamma grid & optimal gamma selection
    grid = BIGRecTrainer._default_gamma_search_values()
    assert len(grid) == 199 and grid[0] == pytest.approx(0.0) and grid[99] == pytest.approx(0.99) and grid[100] == pytest.approx(1.0) and grid[-1] == pytest.approx(99.0)

    gs_trainer = BIGRecTrainer(BIGRecConfig(eval_topk=(2,), eval_metrics=("recall",), eval_protocol="full", grounding_mode="popularity"))
    best = gs_trainer._run_gamma_search(torch.tensor([[0.3, 0.5, 0.7, 2.0]]), torch.tensor([0.0, 0.0, 1.0, 0.0]), [2], [None], torch.device("cpu"), (0.0, 100.0))
    assert best["recall@2"] == pytest.approx(100.0)
    per_k = gs_trainer._evaluate_from_dist_per_k_gammas(torch.tensor([[0.3, 0.5, 0.7, 2.0]]), torch.tensor([0.0, 0.0, 1.0, 0.0]), [2], [None], best, torch.device("cpu"))
    assert per_k["recall@2"] == pytest.approx(1.0)

    # End-to-end promotion via _rank_from_texts
    item_emb = torch.tensor([[0.1, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    promo_trainer = BIGRecTrainer(BIGRecConfig(eval_topk=(2,), eval_metrics=("recall",), eval_protocol="full", grounding_mode="popularity", grounding_gamma=50.0))
    monkeypatch.setattr(promo_trainer, "_extract_embeddings", lambda m, t, texts, bs, dev: torch.zeros(len(texts), 4))
    promo_res = promo_trainer._rank_from_texts(_FakeModel(), _MockTokenizer(), item_emb, ["t"], [2], [None], torch.tensor([0.0, 0.0, 1.0, 0.0]), torch.device("cpu"))
    assert promo_res["recall@2"] == pytest.approx(1.0)


# ── 5. Trainer fit / evaluate / utilities / vLLM / Pipeline ───────────────────


def test_trainer_fit_arguments_callbacks_capping_and_saving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import EarlyStoppingCallback

    # Always pass fp16=False so TrainingArguments stays CPU-safe on CPU-only machines.
    cfg = BIGRecConfig(
        history_max_length=2,
        max_input_length=32,
        max_new_tokens=8,
        sample_num=-1,
        max_steps=1,
        eval_batch_size=1,
        early_stopping_patience=7,
        fp16=False,
    )
    result, captured, mock_hf, tok_saves, padding_sides = _capture_fit_call(tmp_path / "run1", monkeypatch, cfg)
    assert result["checkpoint_path"] == str(tmp_path / "run1")
    mock_hf.train.assert_called_once()
    assert len(captured["train_dataset"]) == 2
    assert len(captured["eval_dataset"]) == 1  # capped to max_steps * eval_batch_size = 1
    assert captured["args"].max_steps == 1
    assert padding_sides == ["left"] and captured["data_collator"].tokenizer.padding_side == "left"
    assert any(str(tmp_path / "run1") in p for p in tok_saves)
    early_cb = next((cb for cb in captured.get("callbacks", []) if isinstance(cb, EarlyStoppingCallback)), None)
    assert early_cb is not None and early_cb.early_stopping_patience == 7

    # When max_steps > epoch_steps, effective_max_steps becomes -1; when max_steps=-1, eval_dataset is uncapped.
    cfg_large = BIGRecConfig(history_max_length=2, max_input_length=32, max_new_tokens=8, max_steps=500, fp16=False)
    _, cap_large, _, _, _ = _capture_fit_call(tmp_path / "run2", monkeypatch, cfg_large)
    assert cap_large["args"].max_steps == -1

    cfg_uncapped = BIGRecConfig(history_max_length=2, max_input_length=32, max_new_tokens=8, max_steps=-1, fp16=False)
    _, cap_uncapped, _, _, _ = _capture_fit_call(tmp_path / "run3", monkeypatch, cfg_uncapped)
    assert len(cap_uncapped["eval_dataset"]) == 2


@pytest.mark.parametrize("split", ["valid", "test"])
def test_trainer_evaluate_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: str) -> None:
    BIGRecTrainer = _import_bigrec_trainer()
    data, _ = _prepare_bigrec_data()
    trainer = BIGRecTrainer(BIGRecConfig(eval_topk=(1, 3), eval_metrics=("recall", "ndcg"), eval_protocol="full", eval_batch_size=2))
    monkeypatch.setattr(
        trainer,
        "_generate_all_titles_vllm",
        lambda frame, lookup, checkpoint_path, work_dir: (["MockTitle"] * len(frame), list(frame[ITEM_ID]), [None] * len(frame)),
    )
    monkeypatch.setattr(trainer, "_load_base_model_for_embedding", lambda *a: _FakeModel())
    monkeypatch.setattr(trainer, "_load_tokenizer", lambda **kw: _MockTokenizer())
    monkeypatch.setattr(trainer, "_precompute_item_embeddings", lambda *a, **kw: torch.zeros(data.get_num_items(), _FakeModel.H))
    monkeypatch.setattr(trainer, "_extract_embeddings", lambda m, t, texts, bs, dev: torch.zeros(len(texts), _FakeModel.H))

    results = trainer.evaluate(data, checkpoint_path=str(tmp_path), split=split)
    assert "recall@1" in results and "ndcg@3" in results


def test_trainer_utilities_and_8bit_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    BIGRecTrainer = _import_bigrec_trainer()
    import transformers

    monkeypatch.delenv("RANK", raising=False)
    assert BIGRecTrainer(BIGRecConfig())._is_main_process() is True
    monkeypatch.setenv("RANK", "0")
    assert BIGRecTrainer(BIGRecConfig())._is_main_process() is True
    monkeypatch.setenv("RANK", "1")
    assert BIGRecTrainer(BIGRecConfig())._is_main_process() is False

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert BIGRecTrainer(BIGRecConfig(device_id=0))._get_device_map() == {"": 0}
    assert BIGRecTrainer(BIGRecConfig(device_id=2))._get_device_map() == {"": 0}

    # Missing bitsandbytes raises clear ImportError.
    monkeypatch.setattr("recbole3.model.bigrec.trainer.find_spec", lambda name: None)
    with pytest.raises(ImportError, match="requires bitsandbytes"):
        BIGRecTrainer(BIGRecConfig(load_in_8bit=True, use_lora=False))._load_model({"": 0})

    # Available bitsandbytes uses BitsAndBytesConfig instead of legacy load_in_8bit kwarg.
    captured: dict[str, Any] = {}

    class _FakeBnB:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_model = _FakeModel()
    fake_model.config = MagicMock()
    monkeypatch.setattr("recbole3.model.bigrec.trainer.find_spec", lambda name: object() if name == "bitsandbytes" else None)
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", _FakeBnB, raising=False)
    monkeypatch.setattr(
        "recbole3.model.bigrec.trainer.AutoModelForCausalLM.from_pretrained",
        lambda path, **kwargs: (captured.update(kwargs), fake_model)[1],
    )
    assert BIGRecTrainer(BIGRecConfig(load_in_8bit=True, use_lora=False))._load_model({"": 0}) is fake_model
    assert "load_in_8bit" not in captured and isinstance(captured["quantization_config"], _FakeBnB)
    assert captured["quantization_config"].kwargs == {"load_in_8bit": True}


def test_vllm_python_resolution_offline_cli_and_top1_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    BIGRecTrainer = _import_bigrec_trainer()

    assert BIGRecTrainer(BIGRecConfig(vllm_conda_env=""))._resolve_vllm_python() == sys.executable
    monkeypatch.setattr(sp, "run", lambda cmd, **kw: types.SimpleNamespace(stdout="/fake/conda/base"))
    with pytest.raises(FileNotFoundError, match="nonexistent_env_xyz"):
        BIGRecTrainer(BIGRecConfig(vllm_conda_env="nonexistent_env_xyz"))._resolve_vllm_python()

    # Subprocess CLI verification (GPU env, LoRA flags, absolute path, quote stripping, nonzero error).
    captured: dict[str, Any] = {}

    def _make_fake_run(outputs: list[str], returncode: int = 0):
        def fake_run(cmd: list[str], env: dict[str, str] | None = None, check: bool = False):
            del check
            captured["cmd"] = cmd
            captured["env"] = env
            if returncode == 0:
                out_idx = cmd.index("--output")
                Path(cmd[out_idx + 1]).write_text(json.dumps(outputs), encoding="utf-8")
            return types.SimpleNamespace(returncode=returncode)

        return fake_run

    monkeypatch.setattr(sp, "run", _make_fake_run(['  "Movie A"  ', '"Movie B"\n', "  Plain  "]))
    cfg_lora = BIGRecConfig(
        vllm_conda_env="", vllm_device_id=1, vllm_tensor_parallel_size=3,
        vllm_gpu_memory_utilization=0.7, use_lora=True, lora_r=16, num_beams=4, max_new_tokens=128,
    )
    cleaned = BIGRecTrainer(cfg_lora)._run_vllm_offline(["p1", "p2", "p3"], str(tmp_path), str(tmp_path))
    assert cleaned == ["Movie A", "Movie B", "Plain"]
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "1,2,3"
    cmd = captured["cmd"]
    assert "-m" not in cmd and cmd[1].endswith("vllm_offline.py") and os.path.isabs(cmd[1])
    assert cmd[cmd.index("--tp") + 1] == "3"
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.7"
    assert cmd[cmd.index("--beam-width") + 1] == "4" and cmd[cmd.index("--max-tokens") + 1] == "128"
    assert cmd[cmd.index("--lora") + 1] == str(tmp_path) and cmd[cmd.index("--lora-rank") + 1] == "16"

    monkeypatch.setattr(sp, "run", _make_fake_run(["A"]))
    BIGRecTrainer(BIGRecConfig(vllm_conda_env="", use_lora=False, vllm_device_id=2))._run_vllm_offline(["p1"], str(tmp_path), str(tmp_path))
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert "--lora" not in captured["cmd"] and "--lora-rank" not in captured["cmd"]

    monkeypatch.setattr(sp, "run", _make_fake_run([], returncode=1))
    with pytest.raises(RuntimeError, match="exited with code 1"):
        BIGRecTrainer(BIGRecConfig(vllm_conda_env="", use_lora=False))._run_vllm_offline(["p1"], str(tmp_path), str(tmp_path))

    # vllm_offline._extract_top1_text handles .sequences, .outputs fallback, response marker, special tokens, and empty outputs.
    beam_seq = types.SimpleNamespace(sequences=[types.SimpleNamespace(text='Prompt\n### Response:\n"Alpha"<|eot_id|>')])
    assert _extract_top1_text(beam_seq) == '"Alpha"'
    beam_out = types.SimpleNamespace(outputs=[types.SimpleNamespace(text='### Response:\n"Beta"<|endoftext|>')])
    assert _extract_top1_text(beam_out) == '"Beta"'
    assert _extract_top1_text(types.SimpleNamespace(sequences=[])) == ""


def test_bigrec_pipeline_guards_and_stage_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _import_bigrec_trainer()
    import recbole3.model.bigrec.pipeline as pipeline_mod
    from recbole3.model.bigrec.pipeline import BIGRecPipeline

    spec = get_model_spec("bigrec")

    # Rejects non-amazon2023_retrieval dataset or non-fields metadata_mode.
    with pytest.raises(ValueError, match="amazon2023_retrieval"):
        BIGRecPipeline(
            cfg=OmegaConf.create({"runtime": {"output_dir": str(tmp_path)}, "dataset": {"name": "stub_dataset"}, "model": {"name": "bigrec"}}),
            model_spec=spec,
        ).run()

    with pytest.raises(ValueError, match="metadata_mode='fields'"):
        BIGRecPipeline(
            cfg=OmegaConf.create(
                {"runtime": {"output_dir": str(tmp_path)}, "dataset": {"name": "amazon2023_retrieval", "metadata_mode": "sentence"}, "model": {"name": "bigrec"}}
            ),
            model_spec=spec,
        ).run()

    # Stage dispatch with mocked dataset & trainer.
    from dataclasses import dataclass, field

    @dataclass(slots=True)
    class _FieldsStubCfg(StubDatasetConfig):
        metadata_mode: str = field(default="fields")

    class _FieldsStubDS(StubDataset):
        config_cls = _FieldsStubCfg

    monkeypatch.setitem(DATASET_TABLE, "amazon2023_retrieval", DatasetSpec(dataset_cls=_FieldsStubDS, config_cls=_FieldsStubCfg))

    class _FakePipelineTrainer:
        def __init__(self, config: BIGRecConfig) -> None:
            self.config = config

        def fit(self, data: Any, *, output_dir: str) -> dict[str, str]:
            return {"checkpoint_path": str(Path(output_dir) / "ckpt")}

        def evaluate(self, data: Any, *, checkpoint_path: str, split: str = "test") -> dict[str, float]:
            del data, checkpoint_path, split
            return {"recall@5": 0.42}

    monkeypatch.setattr(pipeline_mod, "BIGRecTrainer", _FakePipelineTrainer)

    def _run_stage(stage: str, ckpt: str | None = None) -> dict[str, Any]:
        cfg = OmegaConf.create(
            {
                "runtime": {"output_dir": str(tmp_path / f"pipe_{stage}")},
                "dataset": {"name": "amazon2023_retrieval", "metadata_mode": "fields"},
                "model": {"name": "bigrec", "pipeline_stage": stage, "checkpoint_path": ckpt},
            }
        )
        return BIGRecPipeline(cfg=cfg, model_spec=spec).run()

    train_res = _run_stage("training")
    assert train_res["recall@5"] == pytest.approx(0.42) and train_res["checkpoint_path"].endswith("ckpt")

    eval_res = _run_stage("evaluation", ckpt="/tmp/ckpt")
    assert eval_res == {"recall@5": pytest.approx(0.42)}

    with pytest.raises(ValueError, match="checkpoint_path must be set"):
        _run_stage("evaluation", ckpt=None)

    with pytest.raises(ValueError, match="Unknown pipeline_stage"):
        _run_stage("invalid_stage")
