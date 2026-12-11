from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from recbole3.evaluation import EvalConfig
from recbole3.model import RQVAEConfig, RQVAEModel, RQVAEModelDataset, RQVAETrainer, get_model_spec
from recbole3.trainer import OptimizerConfig, TrainerConfig
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


def _prepared_with_sem_embs(tmp_path: Path, *, num_items: int = 8, sem_dim: int = 8) -> StubDataset:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    rng = np.random.default_rng(42)
    embs = rng.standard_normal((num_items, sem_dim)).astype(np.float32)
    np.save(tmp_path / "sem_emb.npy", embs)
    prepared._parser = type("_ParserWithDataDir", (), {"data_dir": tmp_path})()
    return prepared


def test_rqvae_registration_dataset_and_pca(tmp_path: Path) -> None:
    spec = get_model_spec("rqvae")
    assert (spec.config_cls, spec.model_cls, spec.model_data_cls, spec.trainer_cls) == (
        RQVAEConfig,
        RQVAEModel,
        RQVAEModelDataset,
        RQVAETrainer,
    )

    prepared = _prepared_with_sem_embs(tmp_path, num_items=8, sem_dim=8)
    raw_data = RQVAEModelDataset.from_task_dataset(
        prepared,
        model_config=RQVAEConfig(sem_emb_file="sem_emb.npy", sem_emb_dim=8, sem_emb_pca=0),
    )
    assert len(raw_data.get_train_dataset()) == 4  # 4 unique items in StubDataset train split
    assert len(raw_data.get_eval_dataset("test")) == 8
    assert raw_data.get_eval_dataset("test")[0]["embedding"].shape == (8,)

    pca_data = RQVAEModelDataset.from_task_dataset(
        prepared,
        model_config=RQVAEConfig(sem_emb_file="sem_emb.npy", sem_emb_dim=8, sem_emb_pca=4),
    )
    assert pca_data.get_eval_dataset("test")[0]["embedding"].shape == (4,)


@pytest.mark.parametrize("vq_type", ["vq", "ema", "simvq"])
def test_rqvae_model_forward_loss_backward_and_predict_across_vq_types(vq_type: str) -> None:
    cfg = RQVAEConfig(
        hidden_sizes=(8,),
        codebook_num=2,
        codebook_size=4,
        codebook_dim=4,
        sem_emb_dim=8,
        vq_type=vq_type,
        dropout=0.0,
    )
    model = RQVAEModel(cfg)
    x = torch.randn(8, 8)
    model.init_codebook(x)
    assert model._initted is True

    outputs = model.forward({"item_embeddings": x})
    loss_dict = model.compute_loss({"item_embeddings": x}, outputs)
    assert outputs["reconstruction"].shape == (8, 8)
    assert outputs["tokens"].shape == (8, 2)
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)

    model.eval()
    with torch.no_grad():
        tokens = model.predict(x)
    assert tokens.shape == (8, 2)


@pytest.mark.parametrize(
    ("collision_handling", "output_format"),
    [("extend", "int"), ("sinkhorn", "minionerec_index")],
)
def test_rqvae_trainer_smoke_and_sid_generation(
    tmp_path: Path,
    collision_handling: str,
    output_format: str,
) -> None:
    pytest.importorskip("tqdm")
    prepared = _prepared_with_sem_embs(tmp_path, num_items=8, sem_dim=8)
    cfg = RQVAEConfig(
        hidden_sizes=(8,),
        codebook_num=2,
        codebook_size=4,
        codebook_dim=4,
        sem_emb_file="sem_emb.npy",
        sem_emb_dim=8,
        vq_type="vq",
        sid_collision_handling=collision_handling,
        sid_output_format=output_format,  # type: ignore[arg-type]
        sid_output_file="item_sids.json",
    )
    rq_data = RQVAEModelDataset.from_task_dataset(prepared, model_config=cfg)
    model = RQVAEModel(cfg)
    trainer = RQVAETrainer(
        TrainerConfig(
            batch_size=4,
            shuffle=False,
            max_epochs=1,
            optimizer=OptimizerConfig(name="AdamW", kwargs={"lr": 1e-3}),
            eval=EvalConfig(protocol="full"),
        )
    )
    out_dir = tmp_path / f"out_{collision_handling}_{output_format}"
    result = trainer.run(model, rq_data, output_dir=out_dir)

    assert len(result["fit"]["train_history"]) == 1
    assert "collision_rate" in result["test"]["metrics"]
    sid_path = out_dir / "item_sids.json"
    assert sid_path.exists()
    sids = json.loads(sid_path.read_text(encoding="utf-8"))
    assert len(sids) == 8
    if output_format == "minionerec_index":
        assert all(isinstance(tok, str) and tok.startswith("<") for toks in sids.values() for tok in toks)
        assert len({"".join(toks) for toks in sids.values()}) == 8
    else:
        assert all(isinstance(code, int) for codes in sids.values() for code in codes)


def test_rqvae_minionerec_index_disambiguates_duplicates() -> None:
    formatted = RQVAETrainer._to_minionerec_index_json(
        {0: (1, 2), 1: (1, 2), 2: (0, 3)},
        token_prefixes=("a", "b", "c"),
        token_offset=0,
    )
    assert formatted["2"] == ["<a_0>", "<b_3>"]
    assert formatted["0"] == ["<a_1>", "<b_2>", "<c_1>"]
    assert formatted["1"] == ["<a_1>", "<b_2>", "<c_2>"]
