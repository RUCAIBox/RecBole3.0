from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from recbole3.model import LCRecConfig, get_model_spec
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


def _write_sid_file(tmp_path: Path, num_items: int = 8) -> Path:
    sids = {str(i): [i // 4, (i // 2) % 2, i % 2] for i in range(num_items)}
    path = tmp_path / "item_sids.json"
    path.write_text(json.dumps(sids), encoding="utf-8")
    return path


class _FakeLLMTokenizer:
    eos_token_id = 999

    def encode(
        self,
        *,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = True,
        max_length: int = 512,
    ) -> list[int]:
        del truncation
        tokens = [10 + (ord(ch) % 50) for ch in text[:max_length]]
        if add_special_tokens:
            tokens = [1] + tokens
        return tokens[:max_length]

    def convert_tokens_to_ids(self, token: str) -> int:
        return 2 if token == " " else 3


def test_lcrec_registration_and_item_tokenizer(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from recbole3.model.lcrec.data import LCRecItemTokenizer

    spec = get_model_spec("lcrec")
    assert spec.config_cls is LCRecConfig

    sid_path = _write_sid_file(tmp_path, num_items=8)
    tok = LCRecItemTokenizer(LCRecConfig(sid_file=str(sid_path)))
    assert tok.n_digit == 3
    assert tok.tokenize_tuple(5) == ("<1_1>", "<2_0>", "<3_1>")
    assert tok(5) == "<1_1><2_0><3_1>"
    assert "<1_0>" in tok.all_tokens and "<3_1>" in tok.all_tokens

    with pytest.raises(KeyError, match="No SID mapping"):
        tok.tokenize(999)

    with pytest.raises(ValueError, match="sid_file must be specified"):
        LCRecItemTokenizer(LCRecConfig(sid_file=""))

    empty_sid = tmp_path / "empty.json"
    empty_sid.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="is empty"):
        LCRecItemTokenizer(LCRecConfig(sid_file=str(empty_sid)))


def test_lcrec_sft_datasets_train_val_test_and_item_feat(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from recbole3.model.lcrec.data import (
        ItemFeatSFTDataset,
        LCRecItemTokenizer,
        SeqRecSFTDataset,
        get_lcrec_sft_datasets,
    )
    from recbole3.model.lcrec.prompts import item2index_prompts

    sid_path = _write_sid_file(tmp_path, num_items=8)
    cfg = LCRecConfig(
        sid_file=str(sid_path),
        model_name_or_path="tiny-qwen",
        max_item_seq_len=2,
        max_source_length=64,
        max_target_length=32,
        item_title_field="title",
        item_description_field="metadata_text",
    )
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    item_tok = LCRecItemTokenizer(cfg)
    llm_tok = _FakeLLMTokenizer()

    seq_train = SeqRecSFTDataset(cfg, item_tok, llm_tok, split="train", task_data=prepared)  # type: ignore[arg-type]
    seq_train.set_prompt_id(0)
    assert len(seq_train) == 2
    sample = seq_train[0]
    assert sample["input_ids"][-1] == llm_tok.eos_token_id
    assert sample["labels"][0] == -100
    assert sample["labels"][-1] == llm_tok.eos_token_id

    # Test split strips target tokens out of input_ids and keeps only target tokens in labels.
    seq_test = SeqRecSFTDataset(cfg, item_tok, llm_tok, split="test", task_data=prepared)  # type: ignore[arg-type]
    seq_test.set_prompt_id(0)
    test_sample = seq_test[0]
    assert -100 not in test_sample["labels"]
    assert test_sample["labels"][-1] == llm_tok.eos_token_id
    assert len(test_sample["input_ids"]) > 0

    feat_ds = ItemFeatSFTDataset(
        cfg,
        item_tok,
        llm_tok,  # type: ignore[arg-type]
        prompts=item2index_prompts,
        train_item_ids={0, 1},
        item_table=prepared.get_item_table(),
    )
    assert len(feat_ds) == 2

    train_ds, val_ds, test_ds = get_lcrec_sft_datasets(cfg, item_tok, llm_tok, prepared)  # type: ignore[arg-type]
    assert len(train_ds) > len(seq_train)
    assert len(val_ds) == 2 and len(test_ds) == 2


def test_lcrec_pipeline_stage_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_tables: None,
) -> None:
    pytest.importorskip("transformers")
    import recbole3.model.lcrec.pipeline as lcrec_pipeline_mod
    from recbole3.model.lcrec.pipeline import LCRecPipeline

    calls: list[tuple[str, Any]] = []

    class _FakeTrainer:
        def __init__(self, config: LCRecConfig) -> None:
            self.config = config

        def run(self, task_data: Any, *, output_dir: str) -> dict[str, Any]:
            calls.append(("training", output_dir))
            return {"stage": "training", "num_items": task_data.get_num_items()}

        def evaluate(self, task_data: Any, *, checkpoint_path: str) -> dict[str, Any]:
            calls.append(("evaluation", checkpoint_path))
            return {"stage": "evaluation", "checkpoint": checkpoint_path}

    monkeypatch.setattr(lcrec_pipeline_mod, "LCRecTrainer", _FakeTrainer)
    spec = get_model_spec("lcrec")

    def _run_stage(stage: str, ckpt: str = "") -> dict[str, Any]:
        cfg = OmegaConf.create(
            {
                "runtime": {"device": "cpu", "output_dir": str(tmp_path / f"out_{stage}")},
                "dataset": {"name": "stub_dataset"},
                "model": {
                    "name": "lcrec",
                    "pipeline_stage": stage,
                    "model_checkpoint_path": ckpt,
                },
            }
        )
        return LCRecPipeline(cfg=cfg, model_spec=spec).run()

    assert _run_stage("training")["stage"] == "training"
    assert _run_stage("evaluation", ckpt="/tmp/fake_ckpt") == {"stage": "evaluation", "checkpoint": "/tmp/fake_ckpt"}

    with pytest.raises(ValueError, match="model_checkpoint_path"):
        _run_stage("evaluation", ckpt="")

    with pytest.raises(ValueError, match="Unknown pipeline_stage"):
        _run_stage("bogus_stage")
