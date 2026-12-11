from __future__ import annotations

from pathlib import Path

import pytest
import torch

from recbole3.dataset import (
    AgentCFDataset,
    AgentCFDatasetConfig,
    CANDIDATE_ITEM_IDS,
    FrameDataset,
    get_dataset_spec,
)
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import (
    AgentCFConfig,
    AgentCFModel,
    AgentCFModelDataset,
    AgentCFTrainer,
    AgentCFTrainerConfig,
    get_model_spec,
)
from recbole3.model.agentcf.output_parser import (
    fuzzy_match_title,
    parse_evaluation_ranking,
    parse_item_update,
    parse_recommendation,
    parse_user_update,
)
from tests.stubs import full_eval_config, sampled_eval_config


def _write_agentcf_dataset(root: Path, ds_name: str = "MiniCDs") -> Path:
    ds_dir = root / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / f"{ds_name}.train.inter").write_text(
        "user_id:token\titem_id_list:token_seq\titem_id:token\n"
        "u1\ti1\ti2\n"
        "u2\ti2\ti3\n",
        encoding="utf-8",
    )
    (ds_dir / f"{ds_name}.valid.inter").write_text(
        "user_id:token\titem_id_list:token_seq\titem_id:token\n"
        "u1\ti1 i2\ti3\n"
        "u2\ti2 i3\ti4\n",
        encoding="utf-8",
    )
    (ds_dir / f"{ds_name}.test.inter").write_text(
        "user_id:token\titem_id_list:token_seq\titem_id:token\n"
        "u1\ti1 i2 i3\ti4\n"
        "u2\ti2 i3 i4\ti1\n",
        encoding="utf-8",
    )
    (ds_dir / "CDs.item").write_text(
        "item_id\ttitle\tcategory\n"
        "i1\tAlpha Rock\tRock\n"
        "i2\tBravo Jazz\tJazz\n"
        "i3\tCharlie Pop\tPop\n"
        "i4\tDelta Folk\tFolk\n",
        encoding="utf-8",
    )
    return root


class _FakeLLMClient:
    def __init__(self, *, forward_choice: str = "Bravo Jazz") -> None:
        self.forward_choice = forward_choice
        self.calls: int = 0

    def chat_completion_batch(self, messages_list, *, temperature: float | None = None) -> list[str]:
        del temperature
        self.calls += len(messages_list)
        responses: list[str] = []
        for msgs in messages_list:
            prompt = msgs[-1]["content"]
            if "Rank:" in prompt or "rank" in prompt.lower():
                responses.append("Rank:\n1. Delta Folk\n2. Charlie Pop\n3. Alpha Rock")
            elif "updated self-introduction" in prompt.lower() or "self-introduction" in prompt.lower():
                responses.append("My updated self-introduction: I prefer jazz and acoustic folk CDs.")
            elif "first CD" in prompt or "second CD" in prompt:
                responses.append(
                    "The updated description of the first CD is: Energetic stadium rock album.\n"
                    "The updated description of the second CD is: Smooth jazz classic."
                )
            else:
                responses.append(f"Choice: {self.forward_choice}\nExplanation: Matches user taste.")
        return responses


def test_agentcf_output_parsers() -> None:
    choice, explanation = parse_recommendation("Choice: 'Bravo Jazz'\nExplanation: Smooth melody.")
    assert (choice, explanation) == ("Bravo Jazz", "Smooth melody.")
    assert parse_user_update("My updated self-introduction: 'Loves jazz.'") == "Loves jazz."

    neg_desc, pos_desc = parse_item_update(
        "The updated description of the first CD is: Loud rock.\n"
        "The updated description of the second CD is: Calm jazz."
    )
    assert (neg_desc, pos_desc) == ("Loud rock", "Calm jazz")
    assert parse_evaluation_ranking("Rank:\n1. Alpha Rock\n2. Bravo Jazz") == ["Alpha Rock", "Bravo Jazz"]

    title, idx = fuzzy_match_title("Bravo Jzz", ["Alpha Rock", "Bravo Jazz", "Charlie Pop"])
    assert (title, idx) == ("Bravo Jazz", 1)


def test_agentcf_dataset_parses_presplit_files(tmp_path: Path) -> None:
    assert get_dataset_spec("agentcf").dataset_cls is AgentCFDataset
    data_root = _write_agentcf_dataset(tmp_path)
    cfg = AgentCFDatasetConfig(data_dir=str(data_root), dataset_name="MiniCDs", item_file="CDs.item")

    full_ds = AgentCFDataset(cfg).prepare(eval_config=full_eval_config())
    assert (full_ds.get_num_users(), full_ds.get_num_items()) == (2, 4)
    assert len(full_ds.get_train_dataset()) == 2
    assert len(full_ds.get_eval_dataset("valid")) == 2
    assert len(full_ds.get_eval_dataset("test")) == 2

    sampled_ds = AgentCFDataset(cfg).prepare(eval_config=sampled_eval_config(neg_sampling_num=2))
    assert CANDIDATE_ITEM_IDS in sampled_ds.get_eval_dataset("test").frame.columns


def test_agentcf_model_train_step_predict_and_trainer_run(tmp_path: Path) -> None:
    spec = get_model_spec("agentcf")
    assert (spec.config_cls, spec.model_cls, spec.model_data_cls, spec.trainer_cls) == (
        AgentCFConfig,
        AgentCFModel,
        AgentCFModelDataset,
        AgentCFTrainer,
    )

    data_root = _write_agentcf_dataset(tmp_path)
    eval_cfg = EvalConfig(protocol="sampled", neg_sampling_num=2, metrics=(MetricSpec(name="recall", ks=(2,)),))
    prepared = AgentCFDataset(
        AgentCFDatasetConfig(data_dir=str(data_root), dataset_name="MiniCDs", item_file="CDs.item")
    ).prepare(eval_config=eval_cfg)
    model_data = AgentCFModelDataset.from_task_dataset(prepared, model_config=AgentCFConfig())

    for eval_mode in ("basic", "sequential", "rag"):
        cfg = AgentCFConfig(
            evaluation_mode=eval_mode,  # type: ignore[arg-type]
            all_update_rounds=1,
            recall_budget=3,
            save_agent_state=True,
        )
        model = AgentCFModel(cfg)
        fake_client = _FakeLLMClient(forward_choice="Bravo Jazz")
        model._llm_client = fake_client  # type: ignore[assignment]
        model.ensure_initialized(model_data)

        # Direct predict check
        eval_batch = model.build_eval_collator(model_data)(model_data.get_eval_dataset("test").frame)
        cands = torch.tensor([[0, 2, 3], [0, 1, 3]], dtype=torch.long)
        preds = model.predict(eval_batch, k=2, candidate_item_ids=cands)
        assert preds.shape == (2, 2)
        assert preds[0, 0].item() == 3  # "Delta Folk" ranked #1

    # End-to-end AgentCFTrainer.run() with save_agent_state=True
    run_model = AgentCFModel(AgentCFConfig(all_update_rounds=1, recall_budget=3, save_agent_state=True))
    run_model._llm_client = _FakeLLMClient(forward_choice="Bravo Jazz")  # type: ignore[assignment]
    trainer = AgentCFTrainer(AgentCFTrainerConfig(batch_size=2, max_epochs=1, eval=eval_cfg))
    out_dir = tmp_path / "agentcf_out"
    result = trainer.run(run_model, model_data, output_dir=out_dir)
    if getattr(trainer, "_logger", None) is not None:
        trainer._logger.close()

    assert len(result["fit"]["train_history"]) == 1
    assert "recall@2" in result["test"]["metrics"]
    assert (out_dir / "agent_states").exists()
