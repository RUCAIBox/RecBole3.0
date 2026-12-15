from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from recbole3.dataset import ITEM_ID, LABEL, SEEN_ITEM_IDS, USER_ID
from recbole3.model.minionerec.config import MiniOneRecConfig
from recbole3.model.minionerec.data import (
    MINIONEREC_SEQREC_INSTRUCTION,
    MiniOneRecSIDCodec,
    MiniOneRecSFTDataset,
    build_item_alignment_examples,
    build_minionerec_rl_datasets,
    build_sequence_sft_examples,
    load_minionerec_sid_codec,
)
from recbole3.model.minionerec.logits import (
    MiniOneRecConstrainedLogitsProcessor,
    build_minionerec_prefix_allowed_tokens,
)
from recbole3.model.minionerec.pipeline import MiniOneRecPipeline
from recbole3.model.minionerec.rewards import (
    build_minionerec_reward_functions,
    normalize_minionerec_ranking_text,
    normalize_minionerec_rule_text,
)
from recbole3.model.minionerec.trainer import (
    MiniOneRecGenerationCollator,
    MiniOneRecGenerationRetrievalModel,
    MiniOneRecTrainer,
    _select_generated_item_ids,
)
from recbole3.model.rqvae.trainer import RQVAETrainer
from recbole3.run import run_experiment
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


class FakeTokenizer:
    bos_token_id = 101
    eos_token_id = 102
    pad_token_id = 0

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.calls.append(str(text))
        return [self.bos_token_id, *(ord(char) % 97 + 3 for char in text), self.eos_token_id]

    def __call__(self, text: str):
        class Tokenized:
            def __init__(self, input_ids: list[int]) -> None:
                self.input_ids = input_ids

        return Tokenized(self.encode(text))


def _sid_file(tmp_path: Path, num_items: int = 8) -> str:
    path = tmp_path / "item.index.json"
    payload = {str(item_id): [f"<1_{item_id}>", f"<2_{item_id}>", f"<3_{item_id}>"] for item_id in range(num_items)}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _prepared_stub_dataset():
    return StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())


def test_minionerec_sid_codec_and_remapping(tmp_path: Path) -> None:
    codec = MiniOneRecSIDCodec.from_file(_sid_file(tmp_path), num_items=8)
    assert codec.item_sid(3) == "<1_3><2_3><3_3>"
    assert codec.decode_sid("<1_3><2_3><3_3>") == 3
    assert "<2_7>" in codec.all_tokens

    prepared = _prepared_stub_dataset()
    prepared._item_id_map = {100 + item_id: item_id for item_id in range(prepared.get_num_items())}
    raw_path = tmp_path / "raw.index.json"
    raw_path.write_text(
        json.dumps({str(100 + i): [f"<a_{i}>", f"<b_{i}>"] for i in range(prepared.get_num_items())}),
        encoding="utf-8",
    )
    raw_codec = load_minionerec_sid_codec(MiniOneRecConfig(sid_file=str(raw_path), sid_file_item_id_space="raw"), prepared)
    assert raw_codec.item_sid(3) == "<a_3><b_3>" and raw_codec.decode_sid("<a_3><b_3>") == 3


def test_minionerec_sid_codec_duplicate_handling_and_rqvae_export(tmp_path: Path) -> None:
    dup_path = tmp_path / "duplicate.index.json"
    dup_path.write_text(
        json.dumps({"0": ["<a_0>", "<b_0>"], "1": ["<a_0>", "<b_0>"], "2": ["<a_2>", "<b_2>"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate SID strings"):
        MiniOneRecSIDCodec.from_file(str(dup_path), num_items=3)

    codec = MiniOneRecSIDCodec.from_file(str(dup_path), num_items=3, allow_duplicate_sid_aliases=True)
    assert codec.decode_sid("<a_0><b_0>") == 0
    assert codec.decode_sid_candidates("<a_0><b_0>") == (0, 1)
    preds, stats = _select_generated_item_ids(["<a_0><b_0>"], codec, excluded={0}, k=2)
    assert preds == [1, -1]
    assert stats["valid_generations"] == 1 and stats["selected_generations"] == 1

    # RQVAE MiniOneRec index export loads cleanly.
    prepared = _prepared_stub_dataset()
    payload = RQVAETrainer._to_minionerec_index_json(
        {"0": [1, 2, 3], "1": [1, 2, 3], "2": [4, 5, 6], "3": [7, 8, 9]},
        token_prefixes=("a", "b", "c", "d"),
        token_offset=0,
    )
    idx_path = tmp_path / "rqvae.index.json"
    idx_path.write_text(json.dumps(payload), encoding="utf-8")
    exported_codec = load_minionerec_sid_codec(
        MiniOneRecConfig(sid_file=str(idx_path), require_complete_sid_file=False),
        prepared,
    )
    assert exported_codec.item_sid(0) == "<a_1><b_2><c_3><d_1>"
    assert exported_codec.item_sid(1) == "<a_1><b_2><c_3><d_2>"
    assert exported_codec.decode_sid("<a_4><b_5><c_6>") == 2


def test_minionerec_prefix_constraint_multi_step_multi_beam_and_forced_eos() -> None:
    tokenizer = FakeTokenizer()
    sid_a = "<1_2><2_2><3_2>"
    sid_b = "<1_3><2_3><3_3>"
    prefix_allowed_tokens_fn, prefix_token_count = build_minionerec_prefix_allowed_tokens(
        tokenizer,
        (sid_a, sid_b),
        base_model="toy-model",
        prefix_token_count=4,
    )
    toks_a = tokenizer(f"### Response:\n{sid_a}\n").input_ids + [tokenizer.eos_token_id]
    toks_b = tokenizer(f"### Response:\n{sid_b}\n").input_ids + [tokenizer.eos_token_id]
    vocab_size = max(max(toks_a + toks_b) + 1, tokenizer.eos_token_id + 1, 128)

    # Step 0 (_count == 0) + Steps 1..2 (_count >= 1) with num_beams == 2.
    processor = MiniOneRecConstrainedLogitsProcessor(
        prefix_allowed_tokens_fn,
        num_beams=2,
        prefix_token_count=prefix_token_count,
        eos_token_id=tokenizer.eos_token_id,
    )
    scores = torch.zeros((2, vocab_size), dtype=torch.float32)

    # Step 0: shared prefix -> allowed tokens are the first token after prefix_token_count of sid_a / sid_b.
    step0_in = torch.tensor([toks_a[:prefix_token_count], toks_b[:prefix_token_count]], dtype=torch.long)
    step0_out = processor(step0_in, scores)
    expected_step0 = sorted({toks_a[prefix_token_count], toks_b[prefix_token_count]})
    assert torch.isfinite(step0_out[0]).nonzero(as_tuple=True)[0].tolist() == expected_step0
    assert torch.isfinite(step0_out[1]).nonzero(as_tuple=True)[0].tolist() == expected_step0

    # Step 1 (_count == 1): beams advance along sid_a and sid_b; suffix slice is [-1:].
    step1_in = torch.tensor([toks_a[: prefix_token_count + 1], toks_b[: prefix_token_count + 1]], dtype=torch.long)
    step1_out = processor(step1_in, scores)
    assert toks_a[prefix_token_count + 1] in torch.isfinite(step1_out[0]).nonzero(as_tuple=True)[0].tolist()
    assert toks_b[prefix_token_count + 1] in torch.isfinite(step1_out[1]).nonzero(as_tuple=True)[0].tolist()

    # Step 2 (_count == 2): suffix slice is [-2:] -> disambiguates further along each beam.
    step2_in = torch.tensor([toks_a[: prefix_token_count + 2], toks_b[: prefix_token_count + 2]], dtype=torch.long)
    step2_out = processor(step2_in, scores)
    assert toks_a[prefix_token_count + 2] in torch.isfinite(step2_out[0]).nonzero(as_tuple=True)[0].tolist()
    assert toks_b[prefix_token_count + 2] in torch.isfinite(step2_out[1]).nonzero(as_tuple=True)[0].tolist()
    assert processor.stats()["constraint_valid_prefix_checks"] == 6
    assert processor.stats()["constraint_forced_eos_count"] == 0

    # Invalid prefix warns and forces EOS.
    invalid_processor = MiniOneRecConstrainedLogitsProcessor(
        prefix_allowed_tokens_fn,
        num_beams=1,
        prefix_token_count=prefix_token_count,
        eos_token_id=tokenizer.eos_token_id,
    )
    with pytest.warns(RuntimeWarning, match="No valid MiniOneRec tokens"):
        invalid_out = invalid_processor(
            torch.tensor([[999, 998, 997, 996]], dtype=torch.long),
            torch.zeros((1, vocab_size), dtype=torch.float32),
        )
    assert torch.isfinite(invalid_out[0]).nonzero(as_tuple=True)[0].tolist() == [tokenizer.eos_token_id]
    assert invalid_processor.stats()["constraint_forced_eos_count"] == 1


def test_minionerec_sft_examples_alignment_and_label_masking(tmp_path: Path) -> None:
    prepared = _prepared_stub_dataset()
    config = MiniOneRecConfig(sid_file=_sid_file(tmp_path), history_max_length=2)
    codec = MiniOneRecSIDCodec.from_file(config.sid_file, num_items=prepared.get_num_items())

    train_ex = build_sequence_sft_examples(config, codec, prepared, split="train", eval_prompt=False)
    valid_ex = build_sequence_sft_examples(config, codec, prepared, split="valid", eval_prompt=True)
    assert train_ex[0]["input"] == (
        "The user has interacted with items <1_0><2_0><3_0> in chronological order. "
        "Can you predict the next possible item that the user may expect?"
    )
    assert train_ex[0]["output"] == "<1_1><2_1><3_1>\n"
    assert valid_ex[0]["input"] == (
        "Can you predict the next possible item the user may expect, "
        "given the following chronological interaction history: <1_0><2_0><3_0>, <1_1><2_1><3_1>"
    )
    assert valid_ex[0]["target_item_id"] == 2

    align = build_item_alignment_examples(config, codec, prepared)
    assert {"input": "Which item has the title: Alpha Quest?", "output": "<1_0><2_0><3_0>\n"} in align
    assert {"input": 'What is the title of item "<1_0><2_0><3_0>"?', "output": "Alpha Quest\n"} in align

    row = MiniOneRecSFTDataset(
        [{"input": "history prompt", "output": "<1_0><2_0><3_0>\n"}],
        FakeTokenizer(),
        max_len=512,
    )[0]
    assert len(row["input_ids"]) == len(row["attention_mask"]) == len(row["labels"])
    assert row["labels"].count(-100) > 0 and row["labels"][-1] == FakeTokenizer.eos_token_id


def test_minionerec_rl_datasets_prompts_and_exclude_history(tmp_path: Path) -> None:
    prepared = _prepared_stub_dataset()
    sid_path = _sid_file(tmp_path)
    codec = MiniOneRecSIDCodec.from_file(sid_path, num_items=prepared.get_num_items())

    rl_plain = build_minionerec_rl_datasets(
        MiniOneRecConfig(sid_file=sid_path, history_max_length=2, rl_add_item_alignment_tasks=False, rl_add_title_sequence_task=False),
        codec,
        prepared,
    )
    first = rl_plain.train_dataset[0]
    assert first["prompt"].startswith("### User Input: \nThe user has interacted with items <1_0><2_0><3_0>")
    assert first["completion"] == "<1_1><2_1><3_1>\n"
    assert first["excluded_item_ids"] == (0,)
    assert rl_plain.prompt2history[first["prompt"]] == "<1_0><2_0><3_0>"
    assert rl_plain.history2target["<1_0><2_0><3_0>"] == "<1_1><2_1><3_1>\n"
    assert rl_plain.prompt2excluded_item_ids[first["prompt"]] == (0,)

    # Source alignment tasks & list-literal description parsing.
    item_table = prepared.get_item_table()
    item_table.loc[item_table["item_id"] == 0, "description"] = "['first description', 'second description']"
    prepared._item_table = item_table
    rl_align = build_minionerec_rl_datasets(MiniOneRecConfig(sid_file=sid_path, rl_add_title_sequence_task=False), codec, prepared)
    prompts = [row["prompt"] for row in rl_align.train_dataset]
    assert "### User Input: \nWhich item has the title: Alpha Quest?\n\n### Response:\n" in prompts
    assert '### User Input: \nWhat is the title of item "<1_0><2_0><3_0>"?\n\n### Response:\n' not in prompts
    assert (
        '### User Input: \nAn item can be described as follows: "first description". '
        "Which item is it describing?\n\n### Response:\n"
    ) in prompts

    # rl_exclude_history skips unreachable repeated targets.
    train_frame = prepared.get_train_dataset().frame.reset_index(drop=True).copy()
    prepared.get_train_dataset().frame = pd.concat(
        [train_frame, pd.DataFrame([{USER_ID: 0, ITEM_ID: 0, "timestamp": 99, LABEL: 1.0}])],
        ignore_index=True,
    )
    base_kw = dict(sid_file=sid_path, history_max_length=20, rl_add_item_alignment_tasks=False, rl_add_title_sequence_task=False)
    unfiltered = build_minionerec_rl_datasets(MiniOneRecConfig(**base_kw), codec, prepared)
    filtered = build_minionerec_rl_datasets(MiniOneRecConfig(**base_kw, rl_exclude_history=True), codec, prepared)
    repeated_sid = codec.item_sid(0) + "\n"
    assert any(unfiltered.train_dataset[i]["completion"] == repeated_sid and 0 in unfiltered.train_dataset[i]["excluded_item_ids"] for i in range(len(unfiltered.train_dataset)))
    assert not any(filtered.train_dataset[i]["completion"] == repeated_sid and 0 in filtered.train_dataset[i]["excluded_item_ids"] for i in range(len(filtered.train_dataset)))


@pytest.mark.parametrize(
    ("reward_type", "expected_count"),
    [("rule", 1), ("ranking", 2), ("ranking_only", 1)],
)
def test_minionerec_reward_functions(reward_type: str, expected_count: int) -> None:
    config = MiniOneRecConfig(rl_num_generations=3, rl_reward_type=reward_type)
    reward_funcs = build_minionerec_reward_functions(
        config,
        prompt2history={"prompt": "history"},
        history2target={"history": "<1_0><2_0><3_0>\n"},
    )
    assert len(reward_funcs) == expected_count
    prompts = ["prompt", "prompt", "prompt"]
    completions = ["wrong\n", "<1_0><2_0><3_0>\n", "other\n"]

    if reward_type == "rule":
        assert reward_funcs[0](prompts, completions) == [0.0, 1.0, 0.0]
    elif reward_type == "ranking":
        assert reward_funcs[0](prompts, completions) == [0.0, 1.0, 0.0]
        ranking = reward_funcs[1](prompts, completions)
        assert ranking[1] == 0.0 and ranking[0] < ranking[2] < 0.0
    else:
        ranking = reward_funcs[0](prompts, completions)
        assert ranking[1] == 0.0 and ranking[0] < ranking[2] < 0.0


def test_minionerec_rewards_use_each_rows_target_for_identical_prompts() -> None:
    config = MiniOneRecConfig(rl_num_generations=2, rl_reward_type="ranking")
    rule, ranking = build_minionerec_reward_functions(
        config, prompt2history={"same": "history"}, history2target={"history": "validation"}
    )
    prompts = ["same"] * 4
    completions = ["a", "b", "a", "b"]
    targets = ["a", "a", "b", "b"]
    assert rule.score(targets, completions) == [1, 0, 0, 1]
    penalties = ranking.score(targets, completions)
    assert penalties[0] == penalties[3] == 0 and penalties[2] < penalties[1] < 0


def test_minionerec_grpo_preserves_custom_reward_signature() -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from recbole3.model.minionerec.rl import MiniOneRecGRPOTrainer

    def custom(prompts, completions):
        assert prompts == ["same", "same"] and completions == ["a", "a"]
        return [0.0, 0.5]

    (rule,) = build_minionerec_reward_functions(
        MiniOneRecConfig(rl_reward_type="rule"), prompt2history={}, history2target={}
    )
    trainer = MiniOneRecGRPOTrainer.__new__(MiniOneRecGRPOTrainer)
    trainer.reward_funcs = (rule, custom)
    trainer._record_completion_validity = lambda _: None
    rewards = trainer._compute_rewards(
        ["same", "same"], ["a", "a"], targets=["a", "b"], device=torch.device("cpu")
    )
    assert rewards.tolist() == [1, 0.5]


def test_minionerec_reward_normalization_and_grpo_defaults() -> None:
    text = " <1_0><2_0><3_0> \n"
    assert normalize_minionerec_rule_text(text) == "<1_0><2_0><3_0>"
    assert normalize_minionerec_ranking_text(text) == " <1_0><2_0><3_0> "

    cfg = MiniOneRecConfig()
    assert cfg.rl_train_batch_size == 64 and cfg.rl_eval_batch_size == 128
    assert cfg.rl_gradient_accumulation_steps == 2 and cfg.rl_num_train_epochs == 2
    assert cfg.rl_learning_rate == 1.0e-5 and cfg.rl_beta == 1.0e-3
    assert cfg.rl_sync_ref_model is True and cfg.rl_exclude_history is False
    assert cfg.rl_eval_steps == 0.0999 and cfg.allow_duplicate_sid_aliases is False


def test_minionerec_generation_selection_collator_and_prefix_cache(tmp_path: Path) -> None:
    prepared = _prepared_stub_dataset()
    config = MiniOneRecConfig(sid_file=_sid_file(tmp_path), history_max_length=2, topk=(4,), model_name_or_path="toy-model", constraint_cache_size=2)
    codec = MiniOneRecSIDCodec.from_file(config.sid_file, num_items=8)

    predictions, stats = _select_generated_item_ids(
        ["not-a-sid", "<1_2><2_2><3_2>", "<1_2><2_2><3_2>", "<1_3><2_3><3_3>"],
        codec,
        excluded=set(),
        k=4,
    )
    assert predictions == [2, 3, -1, -1]
    assert stats["invalid_generations"] == 1 and stats["duplicate_generations"] == 1 and stats["padded_predictions"] == 2

    tokenizer = FakeTokenizer()
    collator = MiniOneRecGenerationCollator(config, prepared, tokenizer, codec)
    batch = collator(prepared.get_eval_dataset("valid").frame.iloc[[0]])
    valid_ex = build_sequence_sft_examples(config, codec, prepared, split="valid", eval_prompt=True)[0]
    assert tokenizer.calls[0] == MINIONEREC_SEQREC_INSTRUCTION
    assert f'### User Input: \n{valid_ex["input"]}\n\n### Response:\n' in tokenizer.calls
    assert tuple(batch["input_ids"].shape) == (1, len(batch["attention_mask"][0]))

    eval_model = MiniOneRecGenerationRetrievalModel(config, object(), FakeTokenizer(), codec)
    first_entry, first_stats = eval_model._constraint_prefix_for_excluded(set())
    second_entry, second_stats = eval_model._constraint_prefix_for_excluded(set())
    third_entry, third_stats = eval_model._constraint_prefix_for_excluded({0})
    assert first_entry is second_entry and third_entry is not first_entry
    assert first_stats == {"constraint_cache_misses": 1}
    assert second_stats == {"constraint_cache_hits": 1}
    assert third_stats == {"constraint_cache_misses": 1}


@pytest.mark.parametrize(
    ("stage", "method_name", "extra_cfg"),
    [
        ("sft", "run_sft", {}),
        ("grpo", "run_rl", {}),
        ("evaluation", "evaluate", {"model_checkpoint_path": "/tmp/ckpt"}),
    ],
)
def test_minionerec_trainer_run_stage_dispatch_and_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    method_name: str,
    extra_cfg: dict[str, str],
) -> None:
    sid_path = _sid_file(tmp_path)
    calls: list[tuple[str, Path]] = []
    trainer = MiniOneRecTrainer(MiniOneRecConfig(sid_file=sid_path, pipeline_stage=stage, **extra_cfg))
    monkeypatch.setattr(
        trainer,
        method_name,
        lambda task_data, **kw: calls.append((method_name, kw["output_dir"])) or {"stage": stage},
    )
    out = trainer.run(object(), tmp_path / stage)
    assert out == {"stage": stage}
    assert calls == [(method_name, tmp_path / stage)]


def test_minionerec_trainer_run_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sid_file"):
        MiniOneRecTrainer(MiniOneRecConfig(sid_file="", pipeline_stage="sft")).run(object(), tmp_path)

    sid_path = _sid_file(tmp_path)
    with pytest.raises(ValueError, match="model_checkpoint_path"):
        MiniOneRecTrainer(MiniOneRecConfig(sid_file=sid_path, pipeline_stage="evaluation")).run(object(), tmp_path)

    with pytest.raises(ValueError, match="Unknown MiniOneRec pipeline_stage"):
        MiniOneRecTrainer(MiniOneRecConfig(sid_file=sid_path, pipeline_stage="bad")).run(object(), tmp_path)


def test_minionerec_pipeline_smoke_uses_full_eval_and_writes_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_tables,
) -> None:
    del stub_tables
    sid_path = _sid_file(tmp_path)
    output_dir = tmp_path / "outputs"
    captured: dict[str, object] = {}

    def fake_run(self, task_data, *, output_dir):
        valid_frame = task_data.get_eval_dataset("valid").frame
        captured["stage"] = self.config.pipeline_stage
        captured["output_dir"] = Path(output_dir)
        captured["has_seen_item_ids"] = SEEN_ITEM_IDS in valid_frame.columns
        return {
            "fit": {"stage": self.config.pipeline_stage},
            "valid": {"metrics": {"recall@5": 0.0}},
            "test": {"metrics": {"recall@5": 0.0}},
            "checkpoint_path": Path(output_dir) / "checkpoint",
        }

    monkeypatch.setattr(MiniOneRecTrainer, "run", fake_run)
    cfg = OmegaConf.create(
        {
            "runtime": {"device": "cpu", "output_dir": str(output_dir)},
            "dataset": {
                "name": "stub_dataset",
                "processed_dir": str(tmp_path / "processed"),
                "split": {
                    "strategy": "leave_one_out",
                    "order": "chronological",
                    "per_user": True,
                    "valid_holdout_num": 1,
                    "test_holdout_num": 1,
                },
            },
            "model": {
                "name": "minionerec",
                "sid_file": sid_path,
                "model_name_or_path": "toy-model",
                "topk": [5],
                "metrics": ["recall"],
                "exclude_history": True,
            },
        }
    )

    result = run_experiment(cfg)
    assert result["fit"] == {"stage": "sft"}
    assert captured == {"stage": "sft", "output_dir": output_dir, "has_seen_item_ids": True}
    result_json = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    assert result_json["checkpoint_path"] == str(output_dir / "checkpoint")
    assert MiniOneRecPipeline._build_eval_config(MiniOneRecConfig(topk=(5,), metrics=("recall",))).protocol == "full"
    from recbole3.model.minionerec.trainer import _build_recbole_eval_trainer_config

    assert _build_recbole_eval_trainer_config(MiniOneRecConfig(bf16=True)).mixed_precision is None
