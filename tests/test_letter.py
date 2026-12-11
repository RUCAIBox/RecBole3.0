from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from recbole3.evaluation import EvalConfig
from recbole3.model import LETTERConfig, LETTERModel, LETTERModelDataset, LETTERTrainer, get_model_spec
from recbole3.trainer import OptimizerConfig, TrainerConfig
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


def _prepared_with_letter_embs(tmp_path: Path, *, num_items: int = 8, sem_dim: int = 8, cf_dim: int = 4) -> StubDataset:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    rng = np.random.default_rng(7)
    np.save(tmp_path / "sem_emb.npy", rng.standard_normal((num_items, sem_dim)).astype(np.float32))
    torch.save(torch.randn(num_items, cf_dim), tmp_path / "cf_emb.pt")
    prepared._parser = type("_ParserWithDataDir", (), {"data_dir": tmp_path})()
    return prepared


def test_letter_registration_dataset_loading_and_validation(tmp_path: Path) -> None:
    spec = get_model_spec("letter")
    assert (spec.config_cls, spec.model_cls, spec.model_data_cls, spec.trainer_cls) == (
        LETTERConfig,
        LETTERModel,
        LETTERModelDataset,
        LETTERTrainer,
    )

    prepared = _prepared_with_letter_embs(tmp_path, num_items=8, sem_dim=8, cf_dim=4)
    cfg = LETTERConfig(
        layers=(8,),
        codebook_num=2,
        codebook_size=(4, 4),
        codebook_dim=4,
        sk_epsilons=(0.0, 0.0),
        sem_emb_file="sem_emb.npy",
        sem_emb_dim=8,
        cf_emb_file="cf_emb.pt",
    )
    letter_data = LETTERModelDataset.from_task_dataset(prepared, model_config=cfg)
    assert len(letter_data.get_train_dataset()) == 4
    assert len(letter_data.get_eval_dataset("test")) == 8
    sample = letter_data.get_train_dataset()[0]
    assert sample["embedding"].shape == (8,) and sample["cf_embedding"].shape == (4,)

    # Validation guards: missing cf_emb_file, nonexistent path, and dim mismatch.
    with pytest.raises(ValueError, match="cf_emb_file is required"):
        LETTERModelDataset.from_task_dataset(
            prepared,
            model_config=LETTERConfig(sem_emb_file="sem_emb.npy", sem_emb_dim=8, cf_emb_file=""),
        )
    with pytest.raises(ValueError, match="not found"):
        LETTERModelDataset.from_task_dataset(
            prepared,
            model_config=LETTERConfig(sem_emb_file="sem_emb.npy", sem_emb_dim=8, cf_emb_file="missing.pt"),
        )
    with pytest.raises(ValueError, match="must match LETTER codebook_dim"):
        LETTERModelDataset.from_task_dataset(
            prepared,
            model_config=LETTERConfig(codebook_dim=16, sem_emb_file="sem_emb.npy", sem_emb_dim=8, cf_emb_file="cf_emb.pt"),
        )


@pytest.mark.parametrize("loss_type", ["mse", "l1"])
def test_letter_model_losses_diversity_backward_and_predict(loss_type: str) -> None:
    cfg = LETTERConfig(
        layers=(8,),
        codebook_num=2,
        codebook_size=(4, 4),
        codebook_dim=4,
        sk_epsilons=(0.0, 0.0),
        sem_emb_dim=8,
        loss_type=loss_type,
        cf_loss_weight=0.1,
        diversity_loss_weight=0.05,
    )
    model = LETTERModel(cfg)
    sem = torch.randn(6, 8)
    cf = torch.randn(6, 4)
    model.init_codebook(sem)
    model.set_diversity_labels({"0": [0, 0, 1, 1], "1": [0, 1, 0, 1]})

    batch = {"item_embeddings": sem, "cf_embeddings": cf}
    outputs = model.forward(batch)
    losses = model.compute_loss(batch, outputs)
    assert set(losses) == {"loss", "recon_loss", "quant_loss", "cf_loss"}
    assert all(torch.isfinite(val) for val in losses.values())
    losses["loss"].backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)

    with pytest.raises(ValueError, match="same last dimension"):
        model.compute_loss({"item_embeddings": sem, "cf_embeddings": torch.randn(6, 7)}, outputs)

    model.eval()
    with torch.no_grad():
        tokens = model.predict(sem)
    assert tokens.shape == (6, 2)


def test_letter_trainer_cpu_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("tqdm")
    prepared = _prepared_with_letter_embs(tmp_path, num_items=8, sem_dim=8, cf_dim=4)
    cfg = LETTERConfig(
        layers=(8,),
        codebook_num=2,
        codebook_size=(4, 4),
        codebook_dim=4,
        sk_epsilons=(0.0, 0.0),
        sem_emb_file="sem_emb.npy",
        sem_emb_dim=8,
        cf_emb_file="cf_emb.pt",
        sid_collision_handling="extend",
        sid_output_file="letter_sids.json",
    )
    letter_data = LETTERModelDataset.from_task_dataset(prepared, model_config=cfg)
    model = LETTERModel(cfg)
    trainer = LETTERTrainer(
        TrainerConfig(
            batch_size=4,
            shuffle=False,
            max_epochs=1,
            optimizer=OptimizerConfig(name="AdamW", kwargs={"lr": 1e-3}),
            eval=EvalConfig(protocol="full"),
        )
    )
    monkeypatch.setattr(
        LETTERTrainer,
        "_constrained_km",
        staticmethod(lambda data, n_clusters=10: (torch.zeros((2, data.shape[1])), [i % 2 for i in range(len(data))])),
    )

    out_dir = tmp_path / "letter_out"
    result = trainer.run(model, letter_data, output_dir=out_dir)

    assert len(result["fit"]["train_history"]) == 1
    assert "cf_loss" in result["fit"]["train_history"][0]
    assert "collision_rate" in result["test"]["metrics"]
    assert len(json.loads((out_dir / "letter_sids.json").read_text(encoding="utf-8"))) == 8


def test_letter_constrained_km_optional_dependency() -> None:
    pytest.importorskip("k_means_constrained")
    data = np.random.default_rng(0).standard_normal((40, 4)).astype(np.float32)
    centers, labels = LETTERTrainer._constrained_km(data, n_clusters=4)
    assert centers.shape == (4, 4)
    assert len(labels) == 40
    with pytest.raises(ValueError, match="at least n_clusters"):
        LETTERTrainer._constrained_km(data[:2], n_clusters=4)
