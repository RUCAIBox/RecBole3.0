"""Offline checks for the R²ec pipeline, its author data and checkpoint selection."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import accelerate.accelerator as accelerator
import numpy as np
import pandas as pd
import pytest
import torch

from recbole3.dataset import ParsedData, get_dataset_spec
from recbole3.model import get_model_spec
from recbole3.model.r2ec import R2ecConfig, memory, pipeline
from recbole3.model.r2ec.data import (
    ItemPrompter,
    RRecDataCollator,
    UserGenPrompter,
    UserPrompter,
    restore_description_order,
    score_predictions,
)
from recbole3.model.r2ec.utils import RankingMetrics, rollout_weights, selected_metrics
from recbole3.model.r2ec.worker import _stale_evaluations
from recbole3.run import main
from recbole3.utils import LazyImport


def test_r2ec_registration_and_training_requirements():
    spec = get_model_spec("r2ec")
    assert spec.config_cls is R2ecConfig
    assert isinstance(spec.model_cls, LazyImport)
    assert isinstance(spec.pipeline_cls, LazyImport)
    assert spec.pipeline_cls.resolve() is pipeline.R2ecPipeline
    with pytest.raises(ValueError, match="base_model"):
        spec.config_cls(stage="training")


@pytest.fixture
def cohort(monkeypatch):
    # Reverse the catalog so RecBole IDs do not equal native IDs minus one.
    items = pd.DataFrame([
        {"item_id": i, "author_item_id": i, "title": f"item {i}", "description": np.array(["description"]),
         "average_rating": 4.0, "rating_number": 2}
        for i in range(24, 0, -1)
    ])
    users = pd.DataFrame([{"user_id": "u", "author_user_id": "u"}])
    rows = pd.DataFrame([
        {"user_id": "u", "item_id": i, "item_title": f"item {i}", "interaction_id": i,
         "timestamp": i, "author_split": split, "history_item_ids": [1, 2, 1],
         "history_item_title": np.array(["item 1", "item 2", "item 1"]), "history_rating": [3, 5, 4],
         "history_timestamp": [0, 1, 2]}
        for i, split in enumerate(("train", "valid", "test"), 3)
    ])
    parser = get_dataset_spec("amazon2023_retrieval").dataset_cls.parser_cls
    monkeypatch.setattr(parser, "parse", lambda self: ParsedData(rows, users, items))
    return rows


@pytest.mark.parametrize("preset", ["amazon2023_ts_instruments", "amazon2023_ts_games"])
def test_author_export(cohort, tmp_path, preset):
    datasets = pytest.importorskip("datasets")
    result = main(["model=r2ec", f"+experiment={preset}", f"runtime.output_dir={tmp_path.as_posix()}"])
    native = datasets.load_from_disk(result["native_dataset"])
    assert native["item_info"]["item_id"] == [*range(1, 25), 0]
    row = native["test"][0]
    assert (row["user_id"], row["item_id"], row["history_item_id"]) == ("u", 5, [1, 2, 1])
    assert "author_split" not in row and "seen_item_ids" not in row


def test_replay_checks_each_request(cohort, tmp_path):
    path = tmp_path / "predictions.jsonl"
    args = ["model=r2ec", "+experiment=amazon2023_ts_games", "model.stage=evaluation",
            f"model.predictions={path.as_posix()}", f"runtime.output_dir={tmp_path.as_posix()}"]
    row = {"interaction_id": 5, "target_item_id": 5, "rank": 3, "top20_item_ids": list(range(3, 23))}
    path.write_text(json.dumps(row), encoding="utf-8")
    assert main(args)["test"]["metrics"] == {"recall@5": 1.0, "recall@10": 1.0, "ndcg@5": 0.5, "ndcg@10": 0.5}
    array = path.with_suffix(".json")
    array.write_text(json.dumps([{"interaction_id": 5, "label": 5, "ranking": row["top20_item_ids"]}]))
    assert main(args[:-2] + [f"model.predictions={array.as_posix()}", args[-1]])["test"]["metrics"]["ndcg@10"] == 0.5
    for bad in ({"interaction_id": 10}, {"rank": 4}, {"top20_item_ids": list(range(1, 21))},
                {"top20_item_ids": [0, *range(4, 23)]}):
        path.write_text(json.dumps(row | bad), encoding="utf-8")
        with pytest.raises(ValueError):
            main(args)
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        main(args)


def test_rollout_merges_without_modifying_training_weights(monkeypatch):
    base = torch.tensor([1.0], dtype=torch.bfloat16)
    layer = SimpleNamespace(merged=False, disable_adapters=False, active_adapters=["default"],
                            lora_A={"default": 1}, get_delta_weight=lambda _: torch.tensor([0.25]))
    monkeypatch.setitem(sys.modules, "peft.tuners.lora.layer", SimpleNamespace(Linear=type(layer)))
    model = SimpleNamespace(
        prefix="lora_",
        named_modules=lambda: [("base_model.model.q_proj", layer)],
        state_dict=lambda: {"base_model.model.q_proj.base_layer.weight": base, "q_proj.lora_A.weight": base},
    )
    assert dict(rollout_weights(model)) == {"q_proj.weight": torch.tensor([1.25], dtype=torch.bfloat16)}
    assert base.item() == 1.0


def test_selection_uses_validation_step():
    def logs(step, split, score):
        return {"step": step, **{f"eval_{split}_{metric}@{k}": score
                                 for metric in ("hit_rate", "ndcg") for k in (5, 10)}}

    state = SimpleNamespace(
        best_model_checkpoint="checkpoint-4", best_metric=0.25, global_step=8,
        log_history=[logs(4, "valid", 0.25), logs(4, "test", 0.1), logs(8, "test", 0.5)],
    )
    assert selected_metrics(state)["test"]["metrics"]["recall@10"] == 0.1
    state.log_history.pop(1)
    with pytest.raises(RuntimeError, match="test"):
        selected_metrics(state)


@pytest.mark.parametrize("complete", [True, False])
def test_training_requires_adapter_and_metrics(monkeypatch, tmp_path, complete):
    base = tmp_path / "gemma"
    base.mkdir()
    signature = {"model_type": "gemma2", "hidden_size": 2304, "num_hidden_layers": 26}
    (base / "config.json").write_text(json.dumps(signature), encoding="utf-8")
    config = R2ecConfig(stage="training", base_model=str(base))

    def launch(command, *, env, check):
        assert check and env["VLLM_USE_V1"] == "0"
        assert command[command.index("--num_processes") + 1] == "3"
        assert command[-4:-2] == ["--module", "recbole3.model.r2ec.worker"]
        assert command[0] == sys.executable and command[-2] == str(base.resolve())
        zero = Path(command[command.index("--config_file") + 1])
        assert zero.is_file() and zero.parent == Path(pipeline.__file__).parent
        assert json.loads(command[-1])["early_stopping_patience"] == 3
        assert json.loads(command[-1])["dataset_category"] == "Video_Games"
        fit = tmp_path / "fit"
        (fit / "final_checkpoint").mkdir()
        (fit / "final_checkpoint" / "adapter_model.safetensors").touch()
        if complete:
            (fit / "selected-from-0.json").write_text('{"selected_step": 8, "observed_step": 8}', encoding="utf-8")

    monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(run=launch))
    args = (config, 42, "Video_Games", tmp_path / "dataset", tmp_path)
    if complete:
        assert pipeline.run_training(*args)["selected_step"] == 8
    else:
        with pytest.raises(RuntimeError, match="selected adapter"):
            pipeline.run_training(*args)


def test_resume_preserves_validation_patience():
    history = [{"eval_valid_ndcg@10": score} for score in (0.01, 0.02, 0.015)]
    assert _stale_evaluations(history) == 1
    history.extend([{"eval_test_ndcg@10": 0.04}, {"eval_valid_ndcg@10": 0.02}])
    assert _stale_evaluations(history) == 2
    assert _stale_evaluations(history + [{"eval_valid_ndcg@10": 0.03}]) == 0


def test_report_rejects_nonwinning_checkpoint_and_wrong_dataset(tmp_path):
    path = tmp_path / "trainer_state.json"
    records = [
        {"step": step, **{f"eval_{split}_{metric}@{k}": value
                          for k in (5, 10) for metric in ("hit_rate", "ndcg")}}
        for step, value in [(143, 1.0), (286, 0.0)] for split in ("valid", "test")
    ]
    state = dict(global_step=286, eval_steps=143, best_model_checkpoint="checkpoint-143",
                 best_metric=1.0, log_history=records)
    path.write_text(json.dumps(state), encoding="utf-8")
    assert pipeline.report(path, "Musical_Instruments")["selected_step"] == 143
    assert pipeline.report(path, "r2ec_instruments")["selected_step"] == 143
    with pytest.raises(ValueError, match="cadence"):
        pipeline.report(path, "Video_Games")
    state.update(best_model_checkpoint="checkpoint-286", best_metric=0.0)
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(RuntimeError, match="winner"):
        pipeline.report(path, "Musical_Instruments")


def test_resume_uses_the_previous_winning_ranking(tmp_path):
    previous = tmp_path / "previous"
    resume = previous / "checkpoint-429"
    resume.mkdir(parents=True)
    state = {"global_step": 429, "eval_steps": 143, "best_model_checkpoint": str(previous / "checkpoint-286")}
    (resume / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="validation-best"):
        pipeline.check_resume(resume, "Musical_Instruments")
    current = tmp_path / "current"
    assert pipeline.selected_ranking(current, 286, str(resume)) == previous / "rankings/test-286.jsonl"
    assert pipeline.selected_ranking(current, 572, str(resume)) == current / "rankings/test-572.jsonl"


def test_resume_checks_previous_winner_deepspeed_state(tmp_path):
    resume, best = tmp_path / "checkpoint-429", tmp_path / "checkpoint-286"
    resume.mkdir()
    state = {"global_step": 429, "eval_steps": 143, "best_model_checkpoint": str(best)}
    (resume / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
    for folder, step in ((resume, 429), (best, 286)):
        tag = f"global_step{4 * step}"
        (folder / tag).mkdir(parents=True)
        (folder / "latest").write_text(tag, encoding="utf-8")
        (folder / "adapter_model.safetensors").write_bytes(b"adapter")
        (folder / tag / "mp_rank_00_model_states.pt").write_bytes(b"model")
        for rank in range(3):
            (folder / tag / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_bytes(b"optimizer")
    for rank in range(3):
        (resume / f"rng_state_{rank}.pth").write_bytes(b"rng")
        (resume / f"original-item-cache-rank{rank}.safetensors").write_bytes(b"items")
    for name in ("adapter_config.json", "scheduler.pt"):
        (resume / name).write_bytes(b"state")
    assert pipeline.check_resume(resume, "Musical_Instruments") == 429
    shard = best / "global_step1144/bf16_zero_pp_rank_2_mp_rank_00_optim_states.pt"
    shard.write_bytes(b"")
    with pytest.raises(ValueError, match="validation-best.*rank_2"):
        pipeline.check_resume(resume, "Musical_Instruments")
    (best / "latest").unlink()
    with pytest.raises(ValueError, match="validation-best.*latest"):
        pipeline.check_resume(resume, "Musical_Instruments")


def test_incomplete_resume_rejected(tmp_path):
    folder = tmp_path / "checkpoint-429"
    folder.mkdir()
    (folder / "trainer_state.json").write_text('{"global_step":429,"eval_steps":143}', encoding="utf-8")
    (folder / "latest").write_text("global_step1716", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        pipeline.check_resume(folder, "Musical_Instruments")


def test_description_order_replays_seeded_deduplication():
    category = "Musical_Instruments" if sys.hash_info.algorithm == "siphash24" else "Video_Games"
    rows = [{"description": ["α", "echo", "α", "日本語"]}, {"description": []}]
    pipeline._order_descriptions(rows, category)
    expected = ["日本語", "echo", "α"] if category == "Musical_Instruments" else ["日本語", "α", "echo"]
    assert rows == [{"description": expected}, {"description": []}]


def test_archived_description_order(tmp_path):
    path = tmp_path / "order.json"
    parts = [["c", "a", "b"], []]
    digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    spec = {"dataset": "Video_Games", "sha256": digest, "order": [[2, 0, 1]]}
    path.write_text(json.dumps(spec))
    rows = [{"description": ["b", "c", "a"]}, {"description": []}]
    restore_description_order(rows, path, "Video_Games")
    assert [row["description"] for row in rows] == parts
    # Legacy alias still accepted for archived specs.
    rows_legacy = [{"description": ["b", "c", "a"]}, {"description": []}]
    restore_description_order(rows_legacy, path, "r2ec_games")
    assert [row["description"] for row in rows_legacy] == parts
    with pytest.raises(ValueError, match="different"):
        restore_description_order(rows, path, "Musical_Instruments")
    rows[0]["description"][0] = "d"
    with pytest.raises(ValueError, match="digest"):
        restore_description_order(rows, path, "Video_Games")


class GemmaStub:
    generation_prompt = "<start_of_turn>model\n"
    generation_end = "<end_of_turn>"
    pad_token_id = 7

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, continue_final_message=False):
        assert not tokenize and add_generation_prompt != continue_final_message
        prompt = messages[0]["content"] + self.generation_end + "\n"
        if add_generation_prompt:
            return prompt + self.generation_prompt
        reply = messages[-1]["content"]
        # Transformers 4.48 searches the rendered template for the untrimmed
        # reply first. A leading space can make this match the user's example.
        text = prompt + self.generation_prompt + reply.strip()
        match = reply if reply in text else reply.strip()
        return text[:text.rindex(match) + len(match)]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def __call__(self, texts, *, add_special_tokens, padding, truncation, max_length):
        assert truncation and not padding
        ids = [self.encode(t[:max_length], add_special_tokens=add_special_tokens) for t in texts]
        return {"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}


OPTIONS = dict(tokenizer=GemmaStub(), category="Video_Games", emb_token="<answer>", emb_end_token="</answer>")
REQUEST = dict(
    seq_input_ids=[1, 2, 1, 3], history_item_title=["old", "A", "B", "C"], history_rating=[2, 4.5, 5, 3],
    history_timestamp=[0, 3600000, 86250000, 89970000], timestamp=90000000, seq_labels=1, item_title="A",
)


def test_history_window_and_item_prompt():
    chat = UserGenPrompter(**OPTIONS, window_size=3).to_chat_example(REQUEST.copy())
    assert chat["prompt"] == (
        "Analyze in depth and finally recommend next video game I might purchase inside <answer> and </answer>.\n"
        "For example, <answer>a product</answer>.\n\n"
        "Below is my historical video games purchases and ratings (out of 5):\n"
        "1d 0.0h ago: [A] (4.5)\n1h 2.5min ago: [B] (5)\n0.5min ago: [C] (3)"
    )
    item = dict(title="A", average_rating=4.5, rating_number=3, description=["last", "first"])
    prompter = ItemPrompter(GemmaStub(), "Musical_Instruments", {"item_info": [item]},
                            emb_token="<answer>", emb_end_token="</answer>")
    target = prompter.to_chat_example(REQUEST.copy())
    assert target["prompt"] == (
        "Summarize key attributes of the following musical instrument inside <answer> and </answer>.\n\n"
        "Title: A\nUser Rating: 4.5\nNumber of Buyers: 3\nDescription: first last"
    )
    assert target["assistant"] == "<answer>"
    long = prompter.to_chat_example(item | {"description": ["last", "first " * 100]})
    assert long["prompt"].endswith(" ".join(["first"] * 100) + "...")


def test_dataset_conversion_keeps_generation_prompt_and_overwrites_profile_tokens():
    dataset = pytest.importorskip("datasets").Dataset
    data = {"train": dataset.from_list([REQUEST]),
            "item_info": dataset.from_list([dict(title="A", average_rating=4.5, rating_number=3, description=[])])}
    rows = UserGenPrompter(**OPTIONS, dset=data, window_size=4).convert_dataset(split="train")
    generated = rows[0]["user_gen_input_ids"]
    item = ItemPrompter(**OPTIONS, dset=data)
    rows = item.convert_dataset(dset=rows)
    assert rows[0]["item_input_ids"] == item.convert_dataset(split="item_info")[0]["item_input_ids"]
    user = UserPrompter(**OPTIONS, dset=data)
    for profile in ("first", "second"):
        rows = user.convert_dataset(dset=rows.map(lambda row: {"profile": profile}))
        assert rows[0]["user_gen_input_ids"] == generated
        assert rows[0]["user_input_ids"] == generated + list(map(ord, profile + "<answer>"))


def test_rollout_order_and_completion_only_labels():
    user = UserPrompter(**OPTIONS)
    groups = [[" <answer>", "<answer>B</answer>"], ["C", "last"]]
    samples = [user.totensor_multiple(user.to_chat_example(REQUEST | {"profile": group})) for group in groups]
    batch = RRecDataCollator(GemmaStub())(samples)
    labels = batch["multi_user_labels"]
    assert labels.shape == batch["multi_user_input_ids"].shape
    assert (labels[batch["multi_user_attention_mask"] == 0] == -100).all()
    assert ["".join(map(chr, row[row != -100].tolist())) for row in labels] == [
        "<answer>", "<answer>B</answer>", "C<answer>", "last<answer>",
    ]
    with pytest.raises(ValueError, match="truncated"):
        UserPrompter(**OPTIONS, input_ids_max_length=8).totensor_multiple(
            user.to_chat_example(REQUEST | {"profile": ["too long"]})
        )


def test_collator_pads_generation_on_left_and_retrieval_on_right():
    rows = [
        dict(train_data_id=i, seq_labels=i + 1, seq_input_ids=ids, user_gen_input_ids=ids,
             user_gen_attention_mask=[1] * len(ids), item_input_ids=ids, item_attention_mask=[1] * len(ids))
        for i, ids in enumerate(([3, 5], [6]))
    ]
    batch = RRecDataCollator(tokenizer=GemmaStub(), return_tensors="pt")(rows)
    assert batch["train_data_id"] == [0, 1]
    assert batch["seq_labels"].tolist() == [1, 2]
    assert batch["seq_input_ids"].tolist() == [[3, 5], [6, 0]]
    assert batch["user_gen_input_ids_no_pad"] == [[3, 5], [6]]
    assert batch["user_gen_input_ids"].tolist() == [[3, 5], [7, 6]]
    assert batch["user_gen_attention_mask"].tolist() == [[1, 1], [0, 1]]
    assert batch["item_input_ids"].tolist() == [[3, 5], [6, 7]]
    assert batch["item_attention_mask"].tolist() == [[1, 1], [1, 0]]


@pytest.fixture
def trainer():
    pytest.importorskip("transformers", minversion="4.48")
    from recbole3.model.r2ec.trainer import RecPOTrainer

    obj = object.__new__(RecPOTrainer)
    obj.args = SimpleNamespace(
        generation_config=SimpleNamespace(num_return_sequences=3), reward_ndcg_k=2,
        reward_softmax_weight=0.05, advantage_type="gaussian", relabel_topk=1,
        epsilon_low=0.2, epsilon_high=0.28, gather_negs_across_processes=True, mini_batch_size=4,
    )
    obj._stored_metrics = defaultdict(lambda: defaultdict(list))
    obj.item_hs = torch.zeros(4, 2)
    obj.similarity = lambda users, items: users @ items.T
    return obj


@pytest.mark.parametrize("mode,expected", [
    ("gaussian", [0.91079152, 0.15929459, -1.07008600]),
    ("leave-one-out", [0.77700084, 0.28237653, -0.52678382]),
])
def test_group_rewards_and_relabeling(trainer, mode, expected):
    trainer.args.advantage_type = mode
    inputs = {"seq_labels": torch.tensor([1, 3]), "seq_input_ids": torch.tensor([[2, 0], [1, 0]])}
    scores = torch.tensor([
        [[0., 3, 1, 2], [0, 2, 3, 1], [0, 1, 2, 3]],
        [[0., 2, 3, 1], [0, 3, 1, 2], [0, 1, 2, 3]],
    ])
    result = trainer.compute_rec_score(None, inputs, similarity=scores)
    torch.testing.assert_close(result["advantages"], torch.tensor(expected + expected[::-1]))
    assert result["relabel_mask"].tolist() == [True, False, False, False, False, True]
    assert result["in_batch_labels"].tolist() == [0, 0, 0, 1, 1, 1]
    assert result["seq_input_ids"].tolist() == [[2, 0]] * 3 + [[1, 0]] * 3
    assert trainer._stored_metrics["train"]["reward"] == pytest.approx([0.53259343])


def test_catalog_excludes_padding_even_for_longest_history(trainer):
    inputs = {"seq_input_ids": torch.tensor([[2, 1], [1, 0]])}
    users = torch.ones(2, 1)
    items = torch.tensor([[10.], [9.], [8.], [7.]])
    scores, _ = trainer.compute_sim_val(None, inputs, user_h=users, item_h=items)
    assert scores.argmax(1).tolist() == [3, 2]


@pytest.mark.parametrize("processes", [1, 3])
def test_reference_loss_and_gradients(trainer, processes):
    # Replicating detached negatives scales only the local retrieval gradients.
    trainer.accelerator = SimpleNamespace(
        num_processes=processes, process_index=processes - 1,
        gather_for_metrics=lambda values, use_gather_object: values * processes,
    )
    users = torch.tensor([[0.2, 0.3], [0.4, 0.1]], requires_grad=True)
    items = torch.tensor([[0.1, 0.2], [0.6, 0.4]], requires_grad=True)
    logps = torch.tensor([[-0.1, -0.2, -0.3], [-0.4, -0.5, -0.6]], requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    trainer._efficient_forward = lambda *args, **kwargs: (logps, mask, users)
    batch = {
        "advantages": torch.tensor([1., -0.5]), "relabel_mask": torch.tensor([True, False]),
        "in_batch_labels": torch.tensor([0, 1]), "seq_labels": torch.tensor([1, 3]),
        "item_input_ids": torch.zeros(2, 1, dtype=torch.long), "item_attention_mask": torch.ones(2, 1),
    }
    loss = trainer.batch_forward(lambda **kwargs: items, batch, "multi_user")
    loss.backward()
    assert loss.item() == pytest.approx(-0.75)
    torch.testing.assert_close(logps.grad, -mask.float() / 12)
    torch.testing.assert_close(
        users.grad * processes, torch.tensor([[0.06748936, 0.02699575], [-0.05565260, -0.02226104]]),
    )
    torch.testing.assert_close(
        items.grad * processes, torch.tensor([[0.01752633, -0.02936310], [-0.01752633, 0.02936310]]),
    )
    assert not trainer.item_hs.requires_grad
    torch.testing.assert_close(trainer.item_hs[[1, 3]], items.detach())


def test_eval_masks_history_and_scores_each_target_once(trainer):
    trainer.item_hs = torch.eye(4)
    inputs = {
        "seq_labels": torch.tensor([3]), "seq_input_ids": torch.tensor([[2, 0]]),
        "user_input_ids": torch.tensor([[5]]), "user_attention_mask": torch.ones(1, 1),
    }

    class Model:
        training = False

        def __call__(self, **kwargs):
            return torch.tensor([[4., 1., 3., 2.]])

    loss, outputs = trainer.compute_loss(Model(), inputs, return_outputs=True)
    assert loss == 0
    assert outputs.logits.topk(2).indices.tolist() == [[3, 1]]
    assert trainer._stored_metrics["eval"]["ndcg@2"] == [1.]
    assert trainer._stored_metrics["eval"]["advantage"] == [1.]


def test_training_keeps_tail_and_propagates_oom(trainer):
    keys = (
        "multi_user_input_ids", "multi_user_labels", "multi_user_attention_mask",
        "seq_input_ids", "advantages", "in_batch_labels", "relabel_mask",
    )
    batch = {key: torch.arange(6) for key in keys}
    batch.update({key: torch.arange(2) for key in ("seq_labels", "item_input_ids", "item_attention_mask")})
    trainer._prepare_inputs = lambda inputs: inputs
    trainer.get_model_for_eval = lambda: None
    trainer._generate_in_train = lambda *args: {}
    trainer.compute_rec_score = lambda *args: {}
    trainer.optimizer = None
    backward = []
    trainer.accelerator = SimpleNamespace(backward=backward.append)

    def forward(model, rows, prefix):
        assert len(rows["seq_labels"]) == 2
        return torch.tensor(float(len(rows["advantages"])))

    trainer.batch_forward = forward
    assert trainer.training_step(torch.nn.Identity(), batch) == 3
    assert backward == [4, 2]

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("out of memory")

    trainer.batch_forward = oom
    with pytest.raises(torch.cuda.OutOfMemoryError):
        trainer.training_step(torch.nn.Identity(), batch)


def test_tiny_gemma_lora_backward(trainer):
    import transformers

    if not transformers.__version__.startswith("4.48."):
        pytest.skip("The R²ec Gemma worker targets Transformers 4.48.")
    pytest.importorskip("trl")
    peft = pytest.importorskip("peft")
    from recbole3.model.r2ec.model import R2ecModel

    config = transformers.Gemma2Config(
        vocab_size=64, hidden_size=16, head_dim=8, num_attention_heads=2, num_key_value_heads=1,
        intermediate_size=32, num_hidden_layers=2, pad_token_id=0, max_position_embeddings=32,
        sliding_window=16, use_cache=False, cache_implementation=None, attn_implementation="eager",
    )
    lora = peft.LoraConfig(
        task_type="CAUSAL_LM", r=4, lora_alpha=128,
        target_modules=["k_proj", "v_proj", "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = peft.get_peft_model(R2ecModel(config), lora)
    trainer.accelerator = SimpleNamespace(num_processes=1)
    trainer.item_hs = torch.zeros(4, config.hidden_size)
    users = torch.tensor([[1, 4, 5, 6, 2, 0], [1, 8, 7, 9, 10, 2]])
    items = torch.tensor([[1, 3, 7, 2, 0], [1, 4, 10, 11, 2]])
    labels = users.masked_fill(users.eq(0), -100)
    labels[:, :2] = -100
    batch = {
        "multi_user_input_ids": users, "multi_user_attention_mask": users.ne(0).long(), "multi_user_labels": labels,
        "item_input_ids": items, "item_attention_mask": items.ne(0).long(), "seq_labels": torch.tensor([1, 3]),
        "in_batch_labels": torch.tensor([0, 1]), "advantages": torch.tensor([1., -0.5]),
        "relabel_mask": torch.tensor([True, False]),
    }
    loss = trainer.batch_forward(model, batch, "multi_user")
    loss.backward()
    assert loss.item() == pytest.approx(-0.75)
    grads = [param.grad for param in model.parameters() if param.requires_grad]
    assert len(grads) == 28
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    assert any(grad.count_nonzero() for grad in grads)


def test_shifted_completion_scores(monkeypatch, trainer):
    def logps(logits, ids):
        return logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)

    monkeypatch.setitem(sys.modules, "trl.trainer.utils", SimpleNamespace(selective_log_softmax=logps))
    ids = torch.tensor([[2, 1, 3, 5, 6, 0, 0], [1, 2, 4, 3, 0, 0, 0]])
    batch = {"u_input_ids": ids, "u_attention_mask": ids.ne(0),
             "u_labels": torch.tensor([[-100, -100, 3, 5, 6, -100, -100], [-100, -100, -100, 3, -100, -100, -100]])}
    scores = torch.randn(2, 4, 8, requires_grad=True)

    def model(tokens, logits_to_keep, **kwargs):
        assert torch.equal(tokens, ids[:, :4])
        assert logits_to_keep == 3 and kwargs["return_with_last_hidden_states"]
        return SimpleNamespace(logits=scores[:, -logits_to_keep:]), tokens[:, -1]

    values, mask, last = trainer._efficient_forward(model, batch, "u", return_with_last_hidden_states=True)
    assert torch.equal(mask, torch.tensor([[True, True], [False, True]]))
    assert torch.equal(last, torch.tensor([5, 3]))
    torch.testing.assert_close(values, logps(scores[:, 1:3], ids[:, 2:4]))
    values[mask].sum().backward()
    assert scores.grad[1, 1].count_nonzero() == 0 and scores.grad[1, 2].count_nonzero() > 0


class _Tokenizer:
    generation_prompt = "M"
    generation_end = "E"
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "U" + messages[0]["content"] + "M" + (messages[1]["content"] if len(messages) == 2 else "")

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def __call__(self, texts, **kwargs):
        return {"input_ids": [self.encode(text) for text in texts], "attention_mask": [[1] * len(t) for t in texts]}


class _Policy(torch.nn.Module):
    name_or_path = "tiny"

    def forward(self, input_ids, **kwargs):
        # Distinguish the padding entry from real items in the synthetic catalog.
        direction = torch.where(input_ids.eq(ord("~")).any(dim=1), -1, 1)
        return torch.stack([direction * input_ids.sum(1), input_ids[:, 0]], dim=1).float()


def test_rollout_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("transformers", minversion="4.48")
    datasets = pytest.importorskip("datasets")
    from recbole3.model.r2ec.trainer import RecPOTrainer, RecPOTrainingArguments

    class _Trainer(RecPOTrainer):
        def _init_vllm(self, model_name):
            self.loads = 0
            self.llm = SimpleNamespace(generate=self._fake_rollout)
            self.vllm_sampling_params = 4
            self.vllm_no_sampling_params = 1

        def _move_model_to_vllm(self):
            self.loads += 1

        @staticmethod
        def _fake_rollout(prompts, count, use_tqdm):
            assert all(p["prompt_token_ids"][-1] == ord("M") for p in prompts)
            return [SimpleNamespace(outputs=[SimpleNamespace(text=f"sample-{i}") for i in range(count)]) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(TokensPrompt=dict))
    items = [dict(item_id=i, title=str(i) if i else "~", average_rating=4, rating_number=1, description=[])
             for i in [*range(1, 25), 0]]
    rows = [dict(interaction_id=i + 10, item_id=i, item_title=str(i), timestamp=i * 1000, history_item_id=[1],
                 history_item_title=["1"], history_timestamp=[0], history_rating=[4]) for i in (3, 2, 4)]
    data = {split: datasets.Dataset.from_list(rows) for split in ("train", "valid", "test")}
    data["item_info"] = datasets.Dataset.from_list(items)
    args = RecPOTrainingArguments(
        output_dir=str(tmp_path), dataset_category="Video_Games", disable_dropout=False, use_cpu=True,
        report_to="none", batch_eval_metrics=True, remove_unused_columns=False, per_device_eval_batch_size=2,
        reward_ndcg_k=20, generation_config=SimpleNamespace(num_return_sequences=4),
    )
    tokenizer = _Tokenizer()

    metrics = RankingMetrics()
    trainer = _Trainer(_Policy(), args, RRecDataCollator(tokenizer), data, tokenizer, compute_metrics=metrics)
    batch = trainer.data_collator([trainer.train_dataset[i] for i in (1, 0)])
    trainer.state.global_step = 3
    for _ in range(2):
        result = trainer._generate_in_train(trainer.model, batch)
        assert result["multi_user_input_ids"].shape[0] == 8
    assert trainer.loads == 2
    scores = trainer.evaluate()
    assert scores["eval_valid_ndcg@10"] == scores["eval_test_ndcg@10"]
    assert trainer.item_hs.shape == (25, 2)
    path = tmp_path / "rankings" / "test-3.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["interaction_id"] for r in records] == [13, 12, 14]
    assert all(len(r["top20_item_ids"]) == 20 and 1 not in r["top20_item_ids"] for r in records)
    replay = score_predictions(path, {"item_info": items, "test": rows})
    for metric, value in replay.items():
        assert value == pytest.approx(scores["eval_test_" + metric.replace("recall", "hit_rate")])
    assert trainer.compute_metrics is metrics


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_row_softcap_preserves_values_and_gradients(dtype):
    x = torch.linspace(-3, 3, 120, dtype=dtype).reshape(3, 5, 8).requires_grad_()
    expected = torch.tanh(x)
    actual = memory._RowTanh.apply(x)
    grad = torch.randn_like(x)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, x, grad)[0], torch.autograd.grad(expected, x, grad)[0])


def test_offload_all_nonleaf_cuda_activations(monkeypatch):
    source = SimpleNamespace(is_cuda=True, is_leaf=False, device="cuda:0", nbytes=64 << 20, detach=lambda: "local")
    monkeypatch.setattr(memory, "_cpu_copy", lambda tensor: "offloaded")
    assert memory._pack(source) == ("cuda:0", "offloaded")
    source.is_leaf = True
    assert memory._pack(source) == "local"
    source.is_leaf = False
    source.nbytes -= 1
    assert memory._pack(source) == ("cuda:0", "offloaded")
    source.is_cuda = False
    assert memory._pack(source) == "local"


def test_memory_support_scopes_cpu_transport_and_hooks(monkeypatch):
    expected_group = object()
    original_gather, original_tanh = accelerator.gather_object, torch.tanh

    def gather(output, value, group):
        assert group is expected_group
        if isinstance(value, torch.Tensor):
            assert value.device.type == "cpu" and value.is_contiguous()
            assert value.untyped_storage().nbytes() == value.nbytes
        output[:] = [value, value]

    monkeypatch.setattr(memory.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(memory.dist, "new_group", lambda backend, timeout: expected_group)
    monkeypatch.setattr(memory.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(memory.dist, "all_gather_object", gather)

    def collect(value):
        return accelerator.gather_object([value])

    trainer = SimpleNamespace(
        args=SimpleNamespace(use_vllm=True),
        compute_sim_train=collect,
        _gather_and_cat=collect,
        _update_eval_set=collect,
        batch_forward=lambda x: torch.tanh(x * 2),
    )
    memory.install_memory_support(trainer)
    x = torch.arange(16.0).reshape(4, 4)[:, ::2].requires_grad_()
    for method in (trainer.compute_sim_train, trainer._gather_and_cat):
        assert torch.equal(method(x.detach())[1], x)
        with pytest.raises(TypeError, match="detached"):
            method(x)
    assert trainer._update_eval_set({7: "profile"}) == [{7: "profile"}] * 2
    trainer.batch_forward(x).sum().backward()
    assert x.grad is not None
    assert accelerator.gather_object is original_gather and torch.tanh is original_tanh
