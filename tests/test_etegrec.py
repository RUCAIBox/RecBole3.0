from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from recbole3.dataset import ITEM_ID, LABEL, SEEN_ITEM_IDS, TIMESTAMP, USER_ID
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import (
    HISTORY_ITEM_IDS,
    ETEGRecConfig,
    ETEGRecModel,
    ETEGRecModelDataset,
    ETEGRecTrainer,
    ETEGRecTrainerConfig,
    get_model_spec,
)
from recbole3.model.etegrec.data import ETEGRecEvalCollator, ETEGRecTrainCollator, load_semantic_embeddings
from recbole3.model.etegrec.layers import MLPLayers
from recbole3.model.etegrec.pretrain_rqvae import RQVAE as ETEGRecPretrainRQVAE
from recbole3.model.etegrec.pretrain_rqvae import ETEGRecRQVAEPretrainConfig
from recbole3.model.etegrec.pretrain_trainer import ETEGRecRQVAEPretrainTrainer, ETEGRecRQVAEPretrainTrainerConfig
from recbole3.run import compose_config
from recbole3.tools.generate_etegrec_cf_hstu import _resolve_output_path
from recbole3.trainer import CheckpointConfig, EarlyStoppingConfig, Trainer
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


def _require_transformers():
    return pytest.importorskip("transformers")


def _full_eval_with_metrics() -> EvalConfig:
    return EvalConfig(protocol="full", metrics=(MetricSpec(name="recall", ks=(5,)),), exclude_history=True)


def _rows(dataset, columns: list[str]) -> list[dict[str, Any]]:
    return dataset.frame.loc[:, columns].to_dict("records")


def _semantic_emb_file(
    tmp_path: Path,
    *,
    num_items: int = 8,
    dim: int = 4,
    name: str = "semantic_emb.npy",
) -> Path:
    embeddings = np.arange(num_items * dim, dtype=np.float32).reshape(num_items, dim)
    path = tmp_path / name
    np.save(path, embeddings)
    return path


def _tiny_etegrec_config(tmp_path: Path, **overrides: Any) -> ETEGRecConfig:
    kwargs: dict[str, Any] = {
        "history_max_length": 2,
        "semantic_hidden_size": 4,
        "code_num": 8,
        "code_length": 4,
        "num_emb_list": (8, 8, 8),
        "e_dim": 4,
        "layers": (4,),
        "num_layers": 1,
        "num_decoder_layers": 1,
        "d_model": 8,
        "d_ff": 16,
        "num_heads": 2,
        "d_kv": 4,
        "dropout_rate": 0.0,
    }
    kwargs.update(overrides)
    if "semantic_emb_file" not in kwargs:
        kwargs["semantic_emb_file"] = str(
            _semantic_emb_file(tmp_path, num_items=8, dim=int(kwargs["semantic_hidden_size"]))
        )
    return ETEGRecConfig(**kwargs)


def _tiny_etegrec_setup(
    tmp_path: Path,
    *,
    eval_cfg: EvalConfig | None = None,
    **config_overrides: Any,
) -> tuple[ETEGRecModel, ETEGRecModelDataset, dict[str, torch.Tensor]]:
    _require_transformers()
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=eval_cfg or full_eval_config())
    config = _tiny_etegrec_config(tmp_path, **config_overrides)
    etegrec_data = ETEGRecModelDataset.from_task_dataset(prepared, model_config=config)
    model = ETEGRecModel(config)
    collator = model.build_train_collator(etegrec_data)
    batch = collator(etegrec_data.get_train_dataset().frame.iloc[:2])
    return model, etegrec_data, batch


class _DummyAccelerator:
    def __init__(self, *, is_main_process: bool = True, num_processes: int = 1) -> None:
        self.is_main_process = is_main_process
        self.num_processes = num_processes
        self.prepare_calls: list[tuple[Any, ...]] = []
        self.wait_calls = 0
        self.unwrap_calls: list[Any] = []

    def accumulate(self, model):
        del model
        return nullcontext()

    def prepare(self, *args):
        self.prepare_calls.append(args)
        return args[0] if len(args) == 1 else args

    def unwrap_model(self, model):
        self.unwrap_calls.append(model)
        return model

    def backward(self, loss):
        loss.backward()

    def clip_grad_norm_(self, parameters, max_norm):
        del parameters, max_norm

    def wait_for_everyone(self):
        self.wait_calls += 1


class _CountingScheduler:
    def __init__(self) -> None:
        self.steps = 0

    def step(self) -> None:
        self.steps += 1


class _CallOnlyETEGRecModel(ETEGRecModel):
    def __init__(self, config: ETEGRecConfig, output: dict[str, torch.Tensor]):
        super().__init__(config)
        self.output = output
        self.calls: list[dict[str, Any]] = []

    def __call__(self, batch, *args, **kwargs):
        self.calls.append({"batch": batch, "args": args, "kwargs": kwargs})
        return self.output

    def forward(self, batch, *args, **kwargs):  # pragma: no cover
        del batch, args, kwargs
        raise AssertionError("trainer step should call model(...) instead of model.forward(...)")


class _FakeEvalMethod:
    protocol = "full"

    def __init__(self, metrics: dict[str, float] | None = None) -> None:
        self._metrics = metrics if metrics is not None else {}

    def build_eval_collate_fn(self, model, prepared_data):
        del model, prepared_data
        return lambda rows: ({"x": torch.stack([row[0] for row in rows])}, rows)

    def compute_metrics(self, batch_eval_data):
        del batch_eval_data
        return dict(self._metrics)


class _FakeEvalPreparedData:
    def __init__(self, num_items: int = 4) -> None:
        self._num_items = num_items

    def get_eval_dataset(self, split):
        del split
        return TensorDataset(torch.arange(self._num_items))

    def get_num_users(self) -> int:
        return 1

    def get_num_items(self) -> int:
        return self._num_items


# ---------------------------------------------------------------------------
# Registration, config defaults, and validation
# ---------------------------------------------------------------------------


def test_etegrec_model_registration_and_config_defaults() -> None:
    model_spec = get_model_spec("etegrec")
    assert model_spec.config_cls is ETEGRecConfig
    assert model_spec.model_cls is ETEGRecModel
    assert model_spec.model_data_cls is ETEGRecModelDataset
    assert model_spec.trainer_cls is ETEGRecTrainer
    assert model_spec.trainer_config_cls is ETEGRecTrainerConfig

    cfg = compose_config(overrides=["model=etegrec"])
    assert cfg.model.name == "etegrec"
    assert cfg.model.history_max_length == 20
    assert cfg.model.num_beams == 20
    assert list(cfg.model.eval_topk) == [5, 10]
    assert cfg.trainer.monitor == "ndcg@10"
    assert cfg.trainer.eval_steps == 1
    assert int(cfg.trainer.eval_batch_size) == 32
    assert ETEGRecTrainerConfig(eval=full_eval_config()).eval_steps == 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kl_tau": 0.0}, "kl_tau"),
        ({"kl_tau": -0.5}, "kl_tau"),
        ({"kl_logit_mode": "invalid"}, "kl_logit_mode"),
        ({"adapter_layers": (8, 0)}, "adapter_layers"),
        ({"adapter_layers": (-4,)}, "adapter_layers"),
        ({"adapter_dropout": -0.1}, "adapter_dropout"),
        ({"adapter_dropout": 1.0}, "adapter_dropout"),
        ({"sem_emb_pca": -1}, "sem_emb_pca"),
        ({"sent_emb_batch_size": 0}, "sent_emb_batch_size"),
    ],
)
def test_etegrec_config_validation_errors(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ETEGRecConfig(**kwargs)


def test_etegrec_config_normalizes_scalar_adapter_layers() -> None:
    assert ETEGRecConfig(adapter_layers=16).adapter_layers == (16,)  # type: ignore[arg-type]
    assert ETEGRecConfig(adapter_layers=0).adapter_layers == ()  # type: ignore[arg-type]


def test_etegrec_create_accelerator_enables_find_unused_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeDDPKwargs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeAccelerator:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

    monkeypatch.setattr("accelerate.Accelerator", FakeAccelerator)
    monkeypatch.setattr("accelerate.utils.DistributedDataParallelKwargs", FakeDDPKwargs)
    trainer = ETEGRecTrainer(
        ETEGRecTrainerConfig(mixed_precision="fp16", gradient_accumulation_steps=3, eval=full_eval_config())
    )

    trainer.create_accelerator()

    kw = captured["kwargs"]
    assert kw["mixed_precision"] == "fp16"
    assert kw["gradient_accumulation_steps"] == 3
    assert len(kw["kwargs_handlers"]) == 1
    assert kw["kwargs_handlers"][0].kwargs == {"find_unused_parameters": True}

    # When AcceleratorState is already initialized, reuse it (mixed_precision=None)
    # while preserving DDP kwargs and warning on precision mismatch.
    from accelerate.state import AcceleratorState

    monkeypatch.setattr(AcceleratorState, "_shared_state", {"_mixed_precision": "bf16", "initialized": True})
    with pytest.warns(UserWarning, match="AcceleratorState is already initialized"):
        trainer.create_accelerator()
    kw_reused = captured["kwargs"]
    assert kw_reused["mixed_precision"] is None
    assert kw_reused["gradient_accumulation_steps"] == 3
    assert len(kw_reused["kwargs_handlers"]) == 1
    assert kw_reused["kwargs_handlers"][0].kwargs == {"find_unused_parameters": True}


# ---------------------------------------------------------------------------
# Dataset, semantic embeddings, PCA, and path resolution
# ---------------------------------------------------------------------------


def test_etegrec_model_dataset_histories_and_bare_path_resolution(tmp_path: Path) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    emb_file = _semantic_emb_file(tmp_path)

    etegrec_data = ETEGRecModelDataset.from_task_dataset(
        prepared,
        model_config=ETEGRecConfig(
            history_max_length=2,
            semantic_emb_file=str(emb_file),
            semantic_hidden_size=4,
        ),
    )

    assert _rows(etegrec_data.get_train_dataset(), [USER_ID, ITEM_ID, TIMESTAMP, LABEL, HISTORY_ITEM_IDS]) == [
        {USER_ID: 0, ITEM_ID: 1, TIMESTAMP: 2, LABEL: 1.0, HISTORY_ITEM_IDS: (0,)},
        {USER_ID: 1, ITEM_ID: 5, TIMESTAMP: 2, LABEL: 1.0, HISTORY_ITEM_IDS: (4,)},
    ]
    eval_cols = [USER_ID, ITEM_ID, TIMESTAMP, LABEL, SEEN_ITEM_IDS, HISTORY_ITEM_IDS]
    assert _rows(etegrec_data.get_eval_dataset("valid"), eval_cols) == [
        {USER_ID: 0, ITEM_ID: 2, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1), HISTORY_ITEM_IDS: (0, 1)},
        {USER_ID: 1, ITEM_ID: 6, TIMESTAMP: 3, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5), HISTORY_ITEM_IDS: (4, 5)},
    ]
    assert _rows(etegrec_data.get_eval_dataset("test"), eval_cols) == [
        {USER_ID: 0, ITEM_ID: 3, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (0, 1, 2), HISTORY_ITEM_IDS: (1, 2)},
        {USER_ID: 1, ITEM_ID: 7, TIMESTAMP: 4, LABEL: 1.0, SEEN_ITEM_IDS: (4, 5, 6), HISTORY_ITEM_IDS: (5, 6)},
    ]
    assert etegrec_data.semantic_embeddings.shape == (8, 4)
    assert etegrec_data.semantic_embeddings.dtype == torch.float32
    assert etegrec_data.semantic_embeddings[0].tolist() == [0.0, 1.0, 2.0, 3.0]

    # Bare filename resolves under parser.data_dir.
    prepared._parser = type("ParserWithDataDir", (), {"data_dir": tmp_path})()
    bare_data = ETEGRecModelDataset.from_task_dataset(
        prepared,
        model_config=ETEGRecConfig(semantic_emb_file=emb_file.name, semantic_hidden_size=4),
    )
    assert torch.equal(bare_data.semantic_embeddings, etegrec_data.semantic_embeddings)


def test_generate_etegrec_cf_hstu_output_path_resolution(tmp_path: Path) -> None:
    assert _resolve_output_path("etegrec_hstu_emb_256.npy", tmp_path) == tmp_path / "etegrec_hstu_emb_256.npy"
    relative_with_dir = Path("outputs/stage7/etegrec_hstu_emb_256.npy")
    absolute = tmp_path / "custom.npy"
    assert _resolve_output_path(str(relative_with_dir), tmp_path) == relative_with_dir
    assert _resolve_output_path(str(absolute), tmp_path) == absolute


@pytest.mark.parametrize("case", ["empty", "missing", "rows", "dim", "nan", "pca_exceeds"])
def test_etegrec_semantic_embedding_validation_errors(tmp_path: Path, case: str) -> None:
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    if case == "empty":
        with pytest.raises(ValueError, match="semantic_emb_file"):
            ETEGRecModelDataset.from_task_dataset(prepared, model_config=ETEGRecConfig(semantic_emb_file=""))
    elif case == "missing":
        with pytest.raises(FileNotFoundError, match="semantic_emb_file"):
            ETEGRecModelDataset.from_task_dataset(
                prepared,
                model_config=ETEGRecConfig(semantic_emb_file=str(tmp_path / "missing.npy")),
            )
    elif case == "rows":
        with pytest.raises(ValueError, match="Expected 8 rows"):
            ETEGRecModelDataset.from_task_dataset(
                prepared,
                model_config=ETEGRecConfig(
                    semantic_emb_file=str(_semantic_emb_file(tmp_path, num_items=7, dim=4)),
                    semantic_hidden_size=4,
                ),
            )
    elif case == "dim":
        with pytest.raises(ValueError, match="semantic_hidden_size"):
            ETEGRecModelDataset.from_task_dataset(
                prepared,
                model_config=ETEGRecConfig(
                    semantic_emb_file=str(_semantic_emb_file(tmp_path, num_items=8, dim=3)),
                    semantic_hidden_size=4,
                ),
            )
    elif case == "nan":
        arr = np.zeros((8, 4), dtype=np.float32)
        arr[0, 0] = np.nan
        path = tmp_path / "bad.npy"
        np.save(path, arr)
        with pytest.raises(ValueError, match="NaN or infinite"):
            ETEGRecModelDataset.from_task_dataset(
                prepared,
                model_config=ETEGRecConfig(semantic_emb_file=str(path), semantic_hidden_size=4),
            )
    else:
        path = _semantic_emb_file(tmp_path, num_items=8, dim=4)
        with pytest.raises(ValueError, match="cannot exceed"):
            load_semantic_embeddings(
                str(path),
                num_items=8,
                semantic_hidden_size=4,
                sem_emb_pca=5,
                sem_emb_whiten=True,
            )


@pytest.mark.parametrize("whiten", [True, False])
def test_etegrec_pca_and_whitening_reduces_dim_and_trains(tmp_path: Path, whiten: bool) -> None:
    _require_transformers()
    rng = np.random.default_rng(123)
    raw = rng.normal(loc=2.0, scale=3.0, size=(8, 12)).astype(np.float32)
    raw *= np.linspace(0.5, 5.0, 12, dtype=np.float32)
    emb_path = tmp_path / "raw_emb.npy"
    np.save(emb_path, raw)

    model, etegrec_data, batch = _tiny_etegrec_setup(
        tmp_path,
        semantic_emb_file=str(emb_path),
        semantic_hidden_size=12,
        sem_emb_pca=4,
        sem_emb_whiten=whiten,
    )
    assert model.config.effective_semantic_hidden_size == 4
    emb = etegrec_data.semantic_embeddings
    assert emb.shape == (8, 4) and emb.dtype == torch.float32 and torch.isfinite(emb).all()

    emb_np = emb.numpy().astype(np.float64)
    assert np.allclose(emb_np.mean(axis=0), 0.0, atol=1e-5)
    cov = np.cov(emb_np, rowvar=False)
    if whiten:
        assert np.allclose(cov, np.eye(4), atol=1e-4)
    else:
        assert not np.allclose(cov, np.eye(4), atol=1e-2)

    assert model.semantic_embedding is not None and model.semantic_embedding.embedding_dim == 4
    assert model._rqvae_module().in_dim == 4
    assert model.dec_adapter is not None and model.dec_adapter.layers[-1] == 4

    rec_out = model(batch, mode="rec_loss", use_alignment=True, rec_kl_loss=0.1, rec_dec_cl_loss=0.1)
    assert torch.isfinite(rec_out["loss"])
    rec_out["loss"].backward()

    model.zero_grad()
    tok_out = model(batch, mode="tokenizer_loss", use_alignment=True, id_kl_loss=0.1, id_dec_cl_loss=0.1)
    assert torch.isfinite(tok_out["loss"])
    tok_out["loss"].backward()


def test_etegrec_pca_stage2_and_stage3_match_and_load_checkpoint(tmp_path: Path) -> None:
    _require_transformers()
    raw = np.random.default_rng(7).normal(size=(8, 10)).astype(np.float32)
    emb_path = tmp_path / "text_emb.npy"
    np.save(emb_path, raw)

    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    config = _tiny_etegrec_config(
        tmp_path,
        semantic_emb_file=str(emb_path),
        semantic_hidden_size=10,
        sem_emb_pca=4,
        sem_emb_whiten=True,
    )
    stage2_emb = load_semantic_embeddings(
        config.semantic_emb_file,
        num_items=8,
        semantic_hidden_size=config.semantic_hidden_size,
        sem_emb_pca=config.sem_emb_pca,
        sem_emb_whiten=config.sem_emb_whiten,
    )
    etegrec_data = ETEGRecModelDataset.from_task_dataset(prepared, model_config=config)
    assert torch.equal(stage2_emb, etegrec_data.semantic_embeddings)

    pretrain_cfg = ETEGRecRQVAEPretrainConfig(
        num_emb_list=config.num_emb_list,
        e_dim=config.e_dim,
        layers=config.layers,
        kmeans_init=False,
    )
    ckpt_path = tmp_path / "pretrained_pca_rqvae.pt"
    torch.save({"state_dict": ETEGRecPretrainRQVAE(pretrain_cfg, in_dim=int(stage2_emb.shape[1])).state_dict()}, ckpt_path)

    config.rqvae_path = str(ckpt_path)
    model = ETEGRecModel(config)
    model.build_train_collator(etegrec_data)
    assert model._rqvae_module().in_dim == 4
    assert all(q.initted is True for q in model._rqvae_module().rq.vq_layers)


def test_etegrec_auto_generates_and_caches_raw_text_embeddings_with_pca(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    fake_raw = np.random.default_rng(99).normal(size=(8, 6)).astype(np.float32)

    def fake_generate(item_table, *, num_items, text_field, sent_emb_model, batch_size):
        calls.append(
            {
                "num_items": num_items,
                "text_field": text_field,
                "sent_emb_model": sent_emb_model,
                "batch_size": batch_size,
                "rows": len(item_table),
            }
        )
        return fake_raw

    monkeypatch.setattr("recbole3.model.etegrec.data._generate_text_embeddings", fake_generate)

    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    emb_path = tmp_path / "auto_sentence_t5.npy"
    config = ETEGRecConfig(
        semantic_emb_file=str(emb_path),
        semantic_hidden_size=6,
        sem_emb_pca=3,
        sem_emb_whiten=True,
        sent_emb_model="fake/sentence-t5-base",
        sent_emb_batch_size=16,
    )

    data1 = ETEGRecModelDataset.from_task_dataset(prepared, model_config=config)
    assert len(calls) == 1
    assert calls[0]["sent_emb_model"] == "fake/sentence-t5-base"
    assert calls[0]["batch_size"] == 16
    assert emb_path.exists()
    assert np.load(emb_path).shape == (8, 6)
    assert data1.semantic_embeddings.shape == (8, 3)

    data2 = ETEGRecModelDataset.from_task_dataset(prepared, model_config=config)
    assert len(calls) == 1
    assert torch.equal(data1.semantic_embeddings, data2.semantic_embeddings)


# ---------------------------------------------------------------------------
# Collators & MLPLayers
# ---------------------------------------------------------------------------


def test_etegrec_collators_offset_pad_unbounded_empty_and_eval() -> None:
    records = pd.DataFrame(
        [
            {USER_ID: 0, ITEM_ID: 3, HISTORY_ITEM_IDS: (0, 1, 2)},
            {USER_ID: 1, ITEM_ID: 5, HISTORY_ITEM_IDS: (4,)},
        ]
    )
    batch = ETEGRecTrainCollator(ETEGRecConfig(history_max_length=2), prepared_data=object())(records)
    assert batch["input_ids"].dtype == torch.long and batch["input_ids"].tolist() == [[2, 3], [5, 0]]
    assert batch["attention_mask"].dtype == torch.bool and batch["attention_mask"].tolist() == [[True, True], [True, False]]
    assert batch["targets"].dtype == torch.long and batch["targets"].tolist() == [[4], [6]]

    unbounded = ETEGRecTrainCollator(ETEGRecConfig(history_max_length=None), prepared_data=object())(
        [{USER_ID: 0, ITEM_ID: 4, HISTORY_ITEM_IDS: (0, 1, 2, 3)}]
    )
    assert unbounded["input_ids"].tolist() == [[1, 2, 3, 4]]
    assert unbounded["targets"].tolist() == [[5]]

    empty = ETEGRecTrainCollator(ETEGRecConfig(history_max_length=2), prepared_data=object())(
        [{USER_ID: 0, ITEM_ID: 0, HISTORY_ITEM_IDS: ()}]
    )
    assert empty["input_ids"].tolist() == [[0]]
    assert empty["attention_mask"].tolist() == [[False]]
    assert empty["targets"].tolist() == [[1]]

    eval_batch = ETEGRecEvalCollator(ETEGRecConfig(history_max_length=50), prepared_data=object())(
        pd.DataFrame([{USER_ID: 0, ITEM_ID: 3, HISTORY_ITEM_IDS: (0, 1)}])
    )
    assert set(eval_batch) == {"input_ids", "attention_mask"}
    assert eval_batch["input_ids"].tolist() == [[1, 2]]

    with pytest.raises(ValueError, match="history_max_length"):
        ETEGRecTrainCollator(ETEGRecConfig(history_max_length=0), prepared_data=object())


@pytest.mark.parametrize("activation", ["relu", "gelu", "silu", "tanh", "leakyrelu", "elu", "sigmoid", "none"])
def test_etegrec_mlp_layers_supports_all_activations(activation: str) -> None:
    mlp = MLPLayers([8, 12, 10, 4], dropout=0.1, activation=activation, bn=True)
    linears = [m for m in mlp.mlp_layers if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 3
    out = mlp(torch.randn(4, 8))
    assert out.shape == (4, 4) and torch.isfinite(out).all()


def test_etegrec_mlp_layers_rejects_unknown_activation() -> None:
    with pytest.raises(NotImplementedError, match="bogus"):
        MLPLayers([8, 4], activation="bogus")


def test_etegrec_multilayer_adapter_integration(tmp_path: Path) -> None:
    model, _, batch = _tiny_etegrec_setup(
        tmp_path,
        adapter_layers=(12, 10),
        adapter_activation="gelu",
        adapter_dropout=0.1,
    )
    assert model.enc_adapter is not None and model.dec_adapter is not None
    assert model.enc_adapter.layers == [8, 12, 10, 4]
    assert model.dec_adapter.layers == [8, 12, 10, 4]
    assert len([m for m in model.enc_adapter.mlp_layers if isinstance(m, torch.nn.Linear)]) == 3

    out = model(batch, mode="rec_loss", use_alignment=True, rec_kl_loss=0.1, rec_dec_cl_loss=0.1)
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["kl_loss"]) and torch.isfinite(out["dec_cl_loss"])


# ---------------------------------------------------------------------------
# Model initialization, forward modes, alignment losses, predict & KV cache
# ---------------------------------------------------------------------------


def test_etegrec_model_initializes_padded_semantic_embedding_and_rec_forward(tmp_path: Path) -> None:
    model, etegrec_data, batch = _tiny_etegrec_setup(tmp_path)

    assert model.semantic_embedding is not None
    assert model.semantic_embedding.num_embeddings == 9
    assert model.semantic_embedding.embedding_dim == 4
    assert model.semantic_embedding.padding_idx == 0
    assert model.semantic_embedding.weight.requires_grad is False
    assert model.semantic_embedding.weight[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    torch.testing.assert_close(model.semantic_embedding.weight[1:].detach(), etegrec_data.semantic_embeddings)

    outputs = model(batch)
    loss = model.compute_loss(batch, outputs)
    assert outputs["logits"].shape == (2, 4, 8)
    assert loss.shape == () and torch.isfinite(loss)

    with pytest.raises(ValueError, match="forward mode"):
        model(batch, mode="bad")


def test_etegrec_forward_modes_detach_and_weight_losses(tmp_path: Path) -> None:
    model, _, batch = _tiny_etegrec_setup(tmp_path)

    # rqvae mode
    rqvae = model(batch, mode="rqvae")
    assert set(rqvae) == {"loss", "recon_loss", "rq_loss"}
    assert rqvae["loss"].requires_grad and not rqvae["recon_loss"].requires_grad and not rqvae["rq_loss"].requires_grad

    # rec_loss without alignment
    rec_plain = model(batch, mode="rec_loss", use_alignment=False, rec_code_loss=3.0, rec_kl_loss=5.0, rec_dec_cl_loss=7.0)
    assert set(rec_plain) == {"loss", "code_loss", "kl_loss", "dec_cl_loss"}
    assert rec_plain["loss"].requires_grad
    assert all(not rec_plain[k].requires_grad for k in ("code_loss", "kl_loss", "dec_cl_loss"))

    # tokenizer_loss without alignment (must not invoke alignment helper)
    orig_align = model.compute_alignment_loss_parts
    model.compute_alignment_loss_parts = lambda b, o: (_ for _ in ()).throw(AssertionError("unexpected alignment"))  # type: ignore[method-assign]
    tok_plain = model(batch, mode="tokenizer_loss", use_alignment=False, id_vq_loss=2.0, id_code_loss=3.0, id_kl_loss=5.0, id_dec_cl_loss=7.0)
    assert set(tok_plain) == {"loss", "vq_loss", "code_loss", "kl_loss", "dec_cl_loss", "recon_loss", "rq_loss"}
    assert tok_plain["loss"].requires_grad
    assert all(not tok_plain[k].requires_grad for k in ("vq_loss", "code_loss", "kl_loss", "dec_cl_loss", "recon_loss", "rq_loss"))

    # finetune mode skips alignment and rqvae loss
    orig_rqvae = model.compute_rqvae_loss
    model.compute_rqvae_loss = lambda t: (_ for _ in ()).throw(AssertionError("unexpected rqvae"))  # type: ignore[method-assign]
    ft = model(batch, mode="finetune")
    assert set(ft) == {"loss"} and torch.isfinite(ft["loss"])

    # rec_loss & tokenizer_loss with alignment combine weighted components
    model.compute_rqvae_loss = orig_rqvae  # type: ignore[method-assign]
    model.compute_alignment_loss_parts = lambda b, o: {  # type: ignore[method-assign]
        "code_loss": o["loss"],
        "kl_loss": o["loss"] * 0 + 2.0,
        "dec_cl_loss": o["loss"] * 0 + 3.0,
    }
    rec_aligned = model(batch, mode="rec_loss", use_alignment=True, rec_code_loss=5.0, rec_kl_loss=7.0, rec_dec_cl_loss=11.0)
    assert rec_aligned["loss"].item() == pytest.approx(5.0 * rec_aligned["code_loss"].item() + 7.0 * 2.0 + 11.0 * 3.0)

    tok_aligned = model(batch, mode="tokenizer_loss", use_alignment=True, id_vq_loss=5.0, id_code_loss=7.0, id_kl_loss=11.0, id_dec_cl_loss=13.0)
    assert tok_aligned["loss"].item() == pytest.approx(
        5.0 * tok_aligned["vq_loss"].item() + 7.0 * tok_aligned["code_loss"].item() + 11.0 * 2.0 + 13.0 * 3.0
    )
    model.compute_alignment_loss_parts = orig_align  # type: ignore[method-assign]


def test_etegrec_alignment_losses_kl_tau_alpha_and_zero_weight_skip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model_default, data, batch = _tiny_etegrec_setup(tmp_path, kl_tau=1.0)
    cfg_sharp = _tiny_etegrec_config(tmp_path, semantic_emb_file=model_default.config.semantic_emb_file, kl_tau=0.1)
    model_sharp = ETEGRecModel(cfg_sharp)
    model_sharp.ensure_initialized(data)
    model_sharp.load_state_dict(model_default.state_dict())

    model_default.eval()
    model_sharp.eval()
    parts_default = model_default.compute_alignment_loss_parts(batch, model_default(batch))
    parts_sharp = model_sharp.compute_alignment_loss_parts(batch, model_sharp(batch))
    for key in ("code_loss", "kl_loss", "dec_cl_loss"):
        assert parts_default[key].shape == () and torch.isfinite(parts_default[key])
    assert not torch.isclose(parts_default["kl_loss"], parts_sharp["kl_loss"])

    parts_a1 = model_default.compute_rqvae_loss(batch["targets"], alpha=1.0)
    parts_a5 = model_default.compute_rqvae_loss(batch["targets"], alpha=5.0)
    assert torch.isclose(parts_a5["loss"] - parts_a1["loss"], 4.0 * parts_a1["rq_loss"], atol=1e-5)

    model_default.compute_alignment_loss_parts = lambda *a, **kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("alignment should be skipped when all alignment weights are 0")
    )
    assert torch.isfinite(model_default(batch, mode="rec_loss", use_alignment=True, rec_kl_loss=0.0, rec_dec_cl_loss=0.0)["loss"])
    assert torch.isfinite(
        model_default(batch, mode="tokenizer_loss", use_alignment=True, alpha=2.5, id_code_loss=0.0, id_kl_loss=0.0, id_dec_cl_loss=0.0)["loss"]
    )


@pytest.mark.parametrize("kl_logit_mode", ["raw", "zscore", "cos"])
def test_etegrec_kl_logit_modes_forward_and_backward(tmp_path: Path, kl_logit_mode: str) -> None:
    torch.manual_seed(0)
    model, _, batch = _tiny_etegrec_setup(tmp_path, kl_logit_mode=kl_logit_mode, kl_tau=0.1)

    vq = model._rqvae_module().rq.vq_layers[0]
    x = torch.randn(4, model.config.e_dim)
    _, _, _, _, logits = vq(x)
    if kl_logit_mode == "cos":
        expected = torch.matmul(
            torch.nn.functional.normalize(x, dim=-1),
            torch.nn.functional.normalize(vq.embedding.weight, dim=-1).t(),
        ) / 0.1
        torch.testing.assert_close(logits, expected)
        _, _, _, _, scaled_logits = vq(x * 7.5)
        torch.testing.assert_close(scaled_logits, logits, atol=1e-5, rtol=1e-5)
    elif kl_logit_mode == "zscore":
        assert torch.allclose(logits.mean(dim=-1), torch.zeros(4), atol=1e-4)

    rec_out = model(batch, mode="rec_loss", use_alignment=True, rec_kl_loss=0.01, rec_dec_cl_loss=0.03)
    assert torch.isfinite(rec_out["loss"]) and torch.isfinite(rec_out["kl_loss"])
    rec_out["loss"].backward()

    model.zero_grad()
    tok_out = model(batch, mode="tokenizer_loss", use_alignment=True, id_kl_loss=0.0001, id_dec_cl_loss=0.0003)
    assert torch.isfinite(tok_out["loss"]) and torch.isfinite(tok_out["kl_loss"])
    tok_out["loss"].backward()


def test_etegrec_predict_excludes_history_and_rejects_candidates(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model, _, batch = _tiny_etegrec_setup(tmp_path, num_beams=4)
    model.eval()

    # Lazy refresh when item codes are cleared.
    model._item_codes = None
    model._code_to_item_ids = {}
    exclude_item_ids = torch.tensor([[0, 1, 2, 0], [4, 5, 0, 0]], dtype=torch.long)
    exclude_mask = torch.tensor([[True, True, True, False], [True, True, False, False]], dtype=torch.bool)

    preds = model.predict(
        {"input_ids": batch["input_ids"]},
        k=3,
        exclude_item_ids=exclude_item_ids,
        exclude_mask=exclude_mask,
    )
    assert preds.shape == (2, 3)
    assert model._item_codes is not None and len(model._code_to_item_ids) > 0
    row0 = preds[0].tolist()
    row1 = preds[1].tolist()
    assert len(set(row0)) == 3 and set(row0).isdisjoint({0, 1, 2})
    assert len(set(row1)) == 3 and set(row1).isdisjoint({4, 5})
    assert all(0 <= item < 8 for item in row0 + row1)

    empty = model.predict({"input_ids": batch["input_ids"]}, k=0)
    assert empty.shape == (2, 0)

    with pytest.raises(NotImplementedError, match="sampled evaluation"):
        model.predict({"input_ids": batch["input_ids"]}, k=2, candidate_item_ids=torch.tensor([[0, 1], [2, 3]]))


def test_etegrec_kv_cache_matches_uncached_full_prefix_logits(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model, _, batch = _tiny_etegrec_setup(tmp_path)
    model.eval()

    input_ids = batch["input_ids"]
    input_codes = model._item_tokens_to_code_tokens(input_ids).reshape(input_ids.shape[0], -1)
    attention_mask = input_codes.ne(-1)
    encoder_outputs = model._t5_module().get_encoder()(
        inputs_embeds=model._code_input_embeddings(input_codes, attention_mask),
        attention_mask=attention_mask,
        return_dict=True,
    )
    decoder_ids = torch.tensor([[0, 1, 2, 3], [0, 3, 2, 1]], dtype=torch.long)
    full_out = model._forward_code_tokens(
        input_codes=None,
        attention_mask=attention_mask,
        decoder_input_ids=decoder_ids,
        encoder_outputs=encoder_outputs,
        use_cache=False,
        return_latents=False,
    )
    past = None
    step_logits = []
    for step in range(4):
        step_out = model._forward_code_tokens(
            input_codes=None,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_ids[:, step : step + 1],
            encoder_outputs=encoder_outputs,
            past_key_values=past,
            use_cache=True,
            cache_step=step,
            return_latents=False,
        )
        past = step_out.past_key_values
        step_logits.append(step_out.logits)
    assert torch.allclose(full_out.logits, torch.cat(step_logits, dim=1), atol=1e-5)


# ---------------------------------------------------------------------------
# Standalone RQVAE pretraining & checkpoint loading
# ---------------------------------------------------------------------------


def test_etegrec_pretrain_rqvae_kmeans_init_and_cos_loss() -> None:
    torch.manual_seed(0)
    kmeans_model = ETEGRecPretrainRQVAE(
        ETEGRecRQVAEPretrainConfig(num_emb_list=(4, 4, 4), e_dim=4, layers=(4,), kmeans_init=True, kmeans_iters=2),
        in_dim=4,
    )
    embeddings = torch.randn(8, 4)
    out, rq_loss, indices = kmeans_model(embeddings)
    loss, recon_loss = kmeans_model.compute_loss(out, rq_loss, xs=embeddings)
    assert out.shape == embeddings.shape and indices.shape == (8, 3)
    assert torch.isfinite(loss) and torch.isfinite(recon_loss)

    cos_model = ETEGRecPretrainRQVAE(
        ETEGRecRQVAEPretrainConfig(
            num_emb_list=(4, 4),
            e_dim=4,
            layers=(4,),
            dist="cos",
            tau=0.2,
            kmeans_init=False,
            sk_epsilons=(0.0, 0.0),
        ),
        in_dim=4,
    )
    x = torch.randn(16, 4)
    vq = cos_model.rq.vq_layers[0]
    with torch.no_grad():
        latent = cos_model.encoder(x)
        _, _, idx = vq(latent)
        sim_before = torch.nn.functional.cosine_similarity(latent, vq.embedding(idx), dim=-1).mean().item()
    opt = torch.optim.SGD(vq.parameters(), lr=0.5)
    for _ in range(10):
        opt.zero_grad()
        _, vq_loss, _ = vq(latent.detach())
        vq_loss.backward()
        opt.step()
    with torch.no_grad():
        sim_after = torch.nn.functional.cosine_similarity(latent, vq.embedding(idx), dim=-1).mean().item()
    assert sim_after > sim_before


def test_etegrec_pretrain_rqvae_ema_kmeans_init_and_checkpoint_restore() -> None:
    from recbole3.model.etegrec.pretrain_rqvae import EMAVectorQuantizer, VectorQuantizer

    torch.manual_seed(0)
    data = torch.randn(32, 8) + 100.0

    # EMAVectorQuantizer.init_emb should initialize embedding_avg alongside embedding
    # so the first EMA update does not overwrite K-Means centroids with random noise.
    ema_cfg = ETEGRecRQVAEPretrainConfig(
        num_emb_list=(4,),
        e_dim=8,
        vq_type="ema",
        kmeans_init=True,
        kmeans_iters=10,
        sk_epsilons=(0.0,),
        moving_avg_decay=0.99,
    )
    ema = EMAVectorQuantizer(ema_cfg, n_e=4, sk_epsilon=0.0)
    ema.train()
    _ = ema(data)
    assert ema.initted is True
    assert ema.embedding.mean().item() > 90.0

    # Restoring a saved checkpoint must mark kmeans_init quantizers as initialized
    # so resuming training does not overwrite the loaded codebook.
    ema_saved = {k: v.clone() for k, v in ema.state_dict().items()}
    ema_restored = EMAVectorQuantizer(ema_cfg, n_e=4, sk_epsilon=0.0)
    ema_restored.load_state_dict(ema_saved)
    assert ema_restored.initted is True
    ema_restored.init_emb = lambda _data: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("init_emb must not run after load_state_dict")
    )
    ema_restored.train()
    _ = ema_restored(torch.randn(32, 8) - 50.0)

    vq_cfg = ETEGRecRQVAEPretrainConfig(
        num_emb_list=(4,),
        e_dim=8,
        vq_type="vq",
        kmeans_init=True,
        kmeans_iters=10,
        sk_epsilons=(0.0,),
    )
    vq = VectorQuantizer(vq_cfg, n_e=4, sk_epsilon=0.0)
    vq.train()
    _ = vq(data)
    vq_saved = {k: v.clone() for k, v in vq.state_dict().items()}
    vq_restored = VectorQuantizer(vq_cfg, n_e=4, sk_epsilon=0.0)
    vq_restored.load_state_dict(vq_saved)
    assert vq_restored.initted is True
    vq_restored.train()
    _ = vq_restored(torch.randn(32, 8) - 50.0)
    assert torch.allclose(vq_restored.embedding.weight, vq_saved["embedding.weight"])


def test_etegrec_pretrain_rqvae_checkpoint_loads_into_main_model(tmp_path: Path) -> None:
    _require_transformers()
    pretrain_model = ETEGRecPretrainRQVAE(
        ETEGRecRQVAEPretrainConfig(num_emb_list=(8, 8, 8), e_dim=4, layers=(4,), kmeans_init=False),
        in_dim=4,
    )
    dataloader = DataLoader(
        TensorDataset(torch.randn(8, 4)),
        batch_size=4,
        shuffle=False,
        collate_fn=lambda rows: torch.stack([row[0] for row in rows]),
    )
    pretrain_trainer = ETEGRecRQVAEPretrainTrainer(
        ETEGRecRQVAEPretrainTrainerConfig(
            epochs=1,
            batch_size=4,
            eval_step=1,
            warmup_epochs=0,
            num_workers=0,
            device="cpu",
            save_limit=1,
        ),
        pretrain_model,
        output_dir=tmp_path / "rqvae_pretrain",
    )
    checkpoint_path = Path(pretrain_trainer.fit(dataloader)["best_collision_path"])

    main_model, _, _ = _tiny_etegrec_setup(tmp_path, rqvae_path=str(checkpoint_path))
    codes = main_model.refresh_item_codes()
    assert checkpoint_path.exists()
    assert codes.shape == (9, 4) and int(codes[1:, :-1].min()) >= 0


def test_etegrec_rqvae_checkpoint_load_preserves_weights_and_marks_initted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_model, _, _ = _tiny_etegrec_setup(tmp_path)
    state = source_model._rqvae_module().state_dict()
    checked_key = next(k for k, v in state.items() if torch.is_floating_point(v))
    expected = torch.full_like(state[checked_key], 0.314159)
    state[checked_key] = expected.clone()
    checkpoint_path = tmp_path / "fixed_rqvae.pt"
    torch.save({"state_dict": state}, checkpoint_path)

    original_build_rqvae = ETEGRecModel._build_rqvae

    def build_uninitialized(self):
        rqvae = original_build_rqvae(self)
        for q in rqvae.rq.vq_layers:
            q.initted = False
        return rqvae

    monkeypatch.setattr(ETEGRecModel, "_build_rqvae", build_uninitialized)
    loaded_model, _, _ = _tiny_etegrec_setup(tmp_path, rqvae_path=str(checkpoint_path))

    torch.testing.assert_close(loaded_model._rqvae_module().state_dict()[checked_key], expected)
    assert all(q.initted is True for q in loaded_model._rqvae_module().rq.vq_layers)


# ---------------------------------------------------------------------------
# Trainer unit contracts: warmup, freeze policy, schedulers, DDP, eval batch
# ---------------------------------------------------------------------------


def test_etegrec_loss_part_builders_respect_warm_epoch() -> None:
    model = ETEGRecModel(ETEGRecConfig())
    batch = {"targets": torch.tensor([[1], [2]])}
    align_out = {"code_loss": torch.tensor(2.0), "kl_loss": torch.tensor(11.0), "dec_cl_loss": torch.tensor(13.0)}
    rqvae_out = {"loss": torch.tensor(11.0), "recon_loss": torch.tensor(3.0), "rq_loss": torch.tensor(5.0)}
    model.compute_alignment_loss_parts = lambda b, o: align_out  # type: ignore[method-assign]
    model.compute_rqvae_loss = lambda t: rqvae_out  # type: ignore[method-assign]

    # Recommender alignment is active both during (warm_epoch=10) and after (warm_epoch=0) warmup.
    for warm_epoch in (10, 0):
        trainer = ETEGRecTrainer(
            ETEGRecTrainerConfig(warm_epoch=warm_epoch, rec_code_loss=3.0, rec_kl_loss=5.0, rec_dec_cl_loss=7.0, eval=full_eval_config())
        )
        parts = trainer._build_recommender_loss_parts(model, batch, outputs={"loss": torch.tensor(2.0)}, epoch=1)
        assert parts["loss"].item() == pytest.approx(3.0 * 2.0 + 5.0 * 11.0 + 7.0 * 13.0)

    # Tokenizer alignment is skipped before warm_epoch.
    model.compute_alignment_loss_parts = lambda b, o: (_ for _ in ()).throw(AssertionError("unexpected"))  # type: ignore[method-assign]
    trainer_warm = ETEGRecTrainer(
        ETEGRecTrainerConfig(warm_epoch=10, id_vq_loss=2.0, id_code_loss=4.0, id_kl_loss=5.0, id_dec_cl_loss=7.0, eval=full_eval_config())
    )
    tok_before = trainer_warm._build_tokenizer_loss_parts(model, batch, rqvae_out, epoch=1)
    assert tok_before["loss"].item() == pytest.approx(22.0)
    assert tok_before["code_loss"].item() == 0.0 and tok_before["kl_loss"].item() == 0.0

    # Tokenizer alignment is included after warm_epoch.
    model.compute_alignment_loss_parts = lambda b, o: {"code_loss": torch.tensor(7.0), "kl_loss": torch.tensor(13.0), "dec_cl_loss": torch.tensor(17.0)}  # type: ignore[method-assign]
    model.forward = lambda b, *, mode="rec": rqvae_out if mode == "rqvae" else {}  # type: ignore[method-assign]
    trainer_post = ETEGRecTrainer(
        ETEGRecTrainerConfig(warm_epoch=0, id_vq_loss=2.0, id_code_loss=4.0, id_kl_loss=0.0, id_dec_cl_loss=0.0, eval=full_eval_config())
    )
    tok_after = trainer_post._build_tokenizer_loss_parts(model, batch, model(batch, mode="rqvae"), epoch=1)
    assert tok_after["loss"].item() == pytest.approx(2.0 * 11.0 + 4.0 * 7.0)
    assert tok_after["code_loss"].item() == pytest.approx(7.0)


def test_etegrec_freeze_policy_and_branch_train_eval_toggle(tmp_path: Path) -> None:
    model, _, _ = _tiny_etegrec_setup(tmp_path)
    trainer = ETEGRecTrainer(ETEGRecTrainerConfig(eval=full_eval_config()))

    trainer._set_train_mode_for_recommender_step(model)
    assert all(p.requires_grad for p in model.recommender_parameters())
    assert not any(p.requires_grad for p in model.rqvae_parameters())
    assert model.semantic_embedding is not None and not model.semantic_embedding.weight.requires_grad
    assert model._t5 is not None and model._t5.training is True
    assert model._rqvae is not None and model._rqvae.training is False

    trainer._set_train_mode_for_tokenizer_step(model)
    assert not any(p.requires_grad for p in model.recommender_parameters())
    assert all(p.requires_grad for p in model.rqvae_parameters())
    assert not model.semantic_embedding.weight.requires_grad
    assert model._t5.training is False
    assert model._rqvae.training is True


def test_etegrec_scheduler_resolution_and_builders() -> None:
    # Step estimate matches original ETEGRec math.
    trainer = ETEGRecTrainer(
        ETEGRecTrainerConfig(max_epochs=7, cycle=3, gradient_accumulation_steps=2, warmup_steps=8, eval=full_eval_config())
    )
    loader = DataLoader(TensorDataset(torch.arange(10)), batch_size=1)
    steps = trainer._resolve_scheduler_steps(loader)
    assert trainer._get_num_update_steps_per_epoch(loader) == 5
    assert trainer._get_total_training_steps(loader) == 35
    assert steps == {"rec_total_steps": 35, "id_total_steps": 11, "rec_warmup_steps": 8, "id_warmup_steps": 2}

    # Disabled by default.
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(()))], lr=1e-3)
    default_trainer = ETEGRecTrainer(ETEGRecTrainerConfig(eval=full_eval_config()))
    assert default_trainer._build_scheduler(opt, total_steps=2, warmup_steps=0) is None

    # Cosine schedulers (including tiny total_steps with huge warmup, and finetune default).
    _require_transformers()
    cosine_trainer = ETEGRecTrainer(
        ETEGRecTrainerConfig(lr_scheduler_type="cosine", warmup_steps=8000, max_epochs=1, cycle=4, eval=full_eval_config())
    )
    tiny_steps = cosine_trainer._resolve_scheduler_steps(DataLoader(TensorDataset(torch.arange(1)), batch_size=1))
    assert cosine_trainer._build_scheduler(opt, total_steps=tiny_steps["rec_total_steps"], warmup_steps=tiny_steps["rec_warmup_steps"]) is not None
    assert cosine_trainer._build_scheduler(opt, total_steps=tiny_steps["id_total_steps"], warmup_steps=tiny_steps["id_warmup_steps"]) is not None

    ft_trainer = ETEGRecTrainer(ETEGRecTrainerConfig(finetune_enabled=True, eval=full_eval_config()))
    ft_sched = ft_trainer._build_scheduler(
        opt,
        total_steps=2,
        warmup_steps=int(ft_trainer.config.finetune_warmup_steps),
        scheduler_type=ft_trainer.config.finetune_lr_scheduler_type,
        use_config_scheduler=False,
    )
    assert ft_trainer.config.finetune_lr_scheduler_type == "cosine"
    assert ft_trainer.config.finetune_warmup_steps == 0
    assert ft_sched is not None
    opt.step()
    ft_sched.step()


def test_etegrec_step_ddp_call_contract_and_active_scheduler() -> None:
    rec_param = torch.nn.Parameter(torch.tensor(1.0))
    id_param = torch.nn.Parameter(torch.tensor(1.0))
    model = _CallOnlyETEGRecModel(ETEGRecConfig(), {"loss": rec_param * 0 + torch.tensor(2.0)})
    model.recommender_parameters = lambda: [rec_param]  # type: ignore[method-assign]
    model.rqvae_parameters = lambda: [id_param]  # type: ignore[method-assign]
    model.compute_rqvae_loss = lambda t: (_ for _ in ()).throw(AssertionError("should use model(..., mode='tokenizer_loss')"))  # type: ignore[method-assign]
    model.compute_alignment_loss_parts = lambda b, o: (_ for _ in ()).throw(AssertionError("should run inside model(...)"))  # type: ignore[method-assign]

    trainer = ETEGRecTrainer(ETEGRecTrainerConfig(warm_epoch=10, eval=full_eval_config()))
    acc = _DummyAccelerator()
    rec_opt = torch.optim.SGD([rec_param], lr=1e-3)
    id_opt = torch.optim.SGD([id_param], lr=1e-3)
    rec_sched = _CountingScheduler()
    id_sched = _CountingScheduler()
    batch = {"targets": torch.tensor([[1], [2]])}

    trainer._train_recommender_step(model, batch, rec_opt, rec_sched, acc, epoch=1)
    assert rec_sched.steps == 1 and id_sched.steps == 0
    assert model.calls[-1]["kwargs"] == {
        "mode": "rec_loss",
        "use_alignment": True,
        "rec_code_loss": 1.0,
        "rec_kl_loss": 0.0,
        "rec_dec_cl_loss": 0.0,
    }

    id_param.requires_grad_(True)
    model.output = {
        "loss": id_param * 0 + torch.tensor(3.0),
        "vq_loss": torch.tensor(3.0),
        "code_loss": torch.tensor(0.0),
        "kl_loss": torch.tensor(0.0),
        "dec_cl_loss": torch.tensor(0.0),
        "recon_loss": torch.tensor(1.0),
        "rq_loss": torch.tensor(1.0),
    }
    trainer._train_tokenizer_step(model, batch, id_opt, id_sched, acc, epoch=1)
    assert rec_sched.steps == 1 and id_sched.steps == 1
    assert model.calls[-1]["kwargs"]["mode"] == "tokenizer_loss"
    assert model.calls[-1]["kwargs"]["use_alignment"] is False

    # After warm_epoch, tokenizer step enables alignment inside model(...) without unwrapped calls.
    model.output = {**model.output, "loss": id_param * 0 + torch.tensor(3.0)}
    post_trainer = ETEGRecTrainer(ETEGRecTrainerConfig(warm_epoch=0, eval=full_eval_config()))
    post_trainer._train_tokenizer_step(model, batch, id_opt, None, acc, epoch=1)
    assert model.calls[-1]["kwargs"]["use_alignment"] is True


@pytest.mark.parametrize("with_schedulers", [True, False])
def test_etegrec_prepare_joint_and_finetune_components(with_schedulers: bool) -> None:
    trainer = ETEGRecTrainer(ETEGRecTrainerConfig(eval=full_eval_config()))
    model = ETEGRecModel(ETEGRecConfig())
    rec_opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(()))], lr=1e-3)
    id_opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(()))], lr=1e-3)
    loader = DataLoader(TensorDataset(torch.arange(2)), batch_size=1)
    rec_sched = _CountingScheduler() if with_schedulers else None
    id_sched = _CountingScheduler() if with_schedulers else None

    acc_joint = _DummyAccelerator()
    prepared = trainer._prepare_joint_training_components(acc_joint, model, rec_opt, id_opt, loader, rec_sched, id_sched)
    assert prepared == (model, rec_opt, id_opt, loader, rec_sched, id_sched)
    assert None not in acc_joint.prepare_calls[0]
    assert len(acc_joint.prepare_calls[0]) == (6 if with_schedulers else 4)

    acc_ft = _DummyAccelerator()
    ft_opt, ft_sched = trainer._prepare_finetune_components(acc_ft, rec_opt, rec_sched)
    assert ft_opt is rec_opt and ft_sched is rec_sched
    assert acc_ft.prepare_calls == ([(rec_opt, rec_sched)] if with_schedulers else [(rec_opt,)])


def test_etegrec_checkpoint_barriers(tmp_path: Path) -> None:
    trainer = ETEGRecTrainer(ETEGRecTrainerConfig(eval=full_eval_config()))
    acc = _DummyAccelerator()
    model = ETEGRecModel(ETEGRecConfig())
    saved: list[Path] = []
    trainer._save_model_checkpoint = lambda m, a, p: saved.append(p)  # type: ignore[method-assign]
    ckpt = tmp_path / "best_model.pt"
    trainer._save_model_checkpoint_and_wait(model, acc, ckpt)
    assert saved == [ckpt] and acc.wait_calls == 1

    events: list[str] = []
    acc.wait_for_everyone = lambda: events.append("wait")  # type: ignore[method-assign]
    trainer._load_model_checkpoint = lambda m, p: events.append("load")  # type: ignore[method-assign]
    trainer._load_model_checkpoint_with_barrier(model, ckpt, acc)
    assert events == ["wait", "load", "wait"]


def test_etegrec_distributed_evaluation_broadcast_and_device_move(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = ETEGRecTrainer(ETEGRecTrainerConfig(batch_size=8, eval_batch_size=2, eval=full_eval_config()))
    expected = {"split": "valid", "metrics": {"ndcg@10": 0.5}}

    # Single-process delegates to Trainer._run_evaluation.
    super_calls: list[Any] = []
    monkeypatch.setattr(Trainer, "_run_evaluation", lambda self, *a, **kw: super_calls.append(a) or expected)
    assert trainer._run_evaluation(object(), object(), split="valid", accelerator=_DummyAccelerator(num_processes=1), model_is_prepared=True) is expected
    assert len(super_calls) == 1

    # Multi-GPU main process unwraps model, skips preparing dataloader, applies eval_batch_size, moves to device.
    acc_main = _DummyAccelerator(is_main_process=True, num_processes=2)
    linear = torch.nn.Linear(1, 1)
    seen_batch_sizes: list[int] = []
    monkeypatch.setattr(trainer, "create_evaluation_method", lambda prepared: _FakeEvalMethod({"recall@5": 1.0}))
    monkeypatch.setattr(
        trainer,
        "_collect_eval_batch",
        lambda method, model, inputs, records: (
            assert_eq(inputs["x"].device, next(linear.parameters()).device),
            seen_batch_sizes.append(len(records)),
            object(),
        )[-1],
    )
    monkeypatch.setattr(trainer, "_broadcast_evaluation_result", lambda result, acc: result)
    main_res = trainer._run_evaluation(linear, _FakeEvalPreparedData(4), split="valid", accelerator=acc_main, model_is_prepared=True)
    assert main_res["metrics"] == {"recall@5": 1.0}
    assert seen_batch_sizes == [2, 2]
    assert acc_main.prepare_calls == []
    assert acc_main.wait_calls == 2

    # Multi-GPU non-main rank skips forward eval and receives broadcast.
    acc_worker = _DummyAccelerator(is_main_process=False, num_processes=2)
    monkeypatch.setattr(
        trainer,
        "_run_unsharded_evaluation_on_main_process",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("non-main should not eval")),
    )
    monkeypatch.setattr(trainer, "_broadcast_evaluation_result", lambda result, acc: expected if result is None else result)
    assert trainer._run_evaluation(object(), object(), split="valid", accelerator=acc_worker, model_is_prepared=True) is expected
    assert acc_worker.wait_calls == 2

    # _broadcast_evaluation_result for main & worker ranks.
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda objs, src: objs.__setitem__(0, expected) if objs[0] is None else None)
    assert ETEGRecTrainer._broadcast_evaluation_result(expected, acc_main) is expected
    assert ETEGRecTrainer._broadcast_evaluation_result(None, acc_worker) is expected

    # _move_to_device handles nested containers.
    t = torch.tensor([1])
    sentinel = object()
    moved = trainer._move_to_device({"t": t, "tup": (t,), "lst": [t], "plain": sentinel}, torch.device("cpu"))
    assert moved["t"].device.type == "cpu" and moved["tup"][0].device.type == "cpu" and moved["lst"][0].device.type == "cpu"
    assert moved["plain"] is sentinel


def assert_eq(left: Any, right: Any) -> None:
    assert left == right


@pytest.mark.parametrize(("eval_bs", "expected_eval_bs"), [(None, 8), (2, 2), (0, None)])
def test_etegrec_eval_batch_size_resolution(eval_bs: int | None, expected_eval_bs: int | None) -> None:
    trainer = ETEGRecTrainer(ETEGRecTrainerConfig(batch_size=8, eval_batch_size=eval_bs, eval=full_eval_config()))
    ds = TensorDataset(torch.arange(16))
    assert trainer.build_dataloader(ds, lambda rows: rows, shuffle=False).batch_size == 8

    trainer._building_eval_dataloader = True
    try:
        if expected_eval_bs is None:
            with pytest.raises(ValueError, match="eval_batch_size"):
                trainer.build_dataloader(ds, lambda rows: rows, shuffle=False)
        else:
            assert trainer.build_dataloader(ds, lambda rows: rows, shuffle=False).batch_size == expected_eval_bs
            assert trainer.config.batch_size == 8
    finally:
        trainer._building_eval_dataloader = False


# ---------------------------------------------------------------------------
# Finetune, eval_steps, warmup, and E2E trainer integration
# ---------------------------------------------------------------------------


def test_etegrec_finetune_step_contract_and_freeze(tmp_path: Path) -> None:
    rec_param = torch.nn.Parameter(torch.tensor(1.0))
    call_model = _CallOnlyETEGRecModel(ETEGRecConfig(), {"loss": rec_param * 0 + torch.tensor(2.0)})
    call_model.recommender_parameters = lambda: [rec_param]  # type: ignore[method-assign]
    call_model.rqvae_parameters = lambda: []  # type: ignore[method-assign]
    call_model.compute_alignment_loss_parts = lambda b, o: (_ for _ in ()).throw(AssertionError("no alignment"))  # type: ignore[method-assign]
    call_model.compute_rqvae_loss = lambda t: (_ for _ in ()).throw(AssertionError("no rqvae"))  # type: ignore[method-assign]
    call_model.compute_loss = lambda b, o: (_ for _ in ()).throw(AssertionError("use mode='finetune' loss"))  # type: ignore[method-assign]

    trainer = ETEGRecTrainer(ETEGRecTrainerConfig(eval=full_eval_config()))
    sched = _CountingScheduler()
    loss = trainer._finetune_step(
        call_model,
        {"targets": torch.tensor([[1], [2]])},
        torch.optim.SGD([rec_param], lr=1e-3),
        sched,
        _DummyAccelerator(),
    )
    assert loss.item() == pytest.approx(2.0) and sched.steps == 1
    assert call_model.calls[-1]["kwargs"] == {"mode": "finetune"}

    real_model, _, batch = _tiny_etegrec_setup(tmp_path)
    trainer._finetune_step(real_model, batch, torch.optim.SGD(list(real_model.recommender_parameters()), lr=1e-3), None, _DummyAccelerator())
    assert all(p.requires_grad for p in real_model.recommender_parameters())
    assert not any(p.requires_grad for p in real_model.rqvae_parameters())
    assert real_model.semantic_embedding is not None and not real_model.semantic_embedding.weight.requires_grad


def test_etegrec_finetune_disabled_and_missing_best_guard(tmp_path: Path) -> None:
    model, data, _ = _tiny_etegrec_setup(tmp_path, num_beams=3, eval_topk=(3,))
    disabled_trainer = ETEGRecTrainer(
        ETEGRecTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=1,
            finetune_enabled=False,
            monitor="recall@5",
            checkpoint=CheckpointConfig(save_best=True, save_last=True),
            eval=_full_eval_with_metrics(),
        )
    )
    res = disabled_trainer.fit(model, data, output_dir=tmp_path / "disabled")
    assert "finetune_train_history" not in res
    assert res["checkpoint_paths"]["best"].endswith("best_model.pt")
    assert Path(res["checkpoint_paths"]["best"]).exists()

    bad_trainer = ETEGRecTrainer(
        ETEGRecTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=1,
            finetune_enabled=True,
            finetune_epochs=1,
            monitor="recall@5",
            checkpoint=CheckpointConfig(save_best=False, save_last=False),
            eval=_full_eval_with_metrics(),
        )
    )
    with pytest.raises(ValueError, match="joint best checkpoint"):
        bad_trainer.fit(model, data, output_dir=tmp_path / "missing-best")


def test_etegrec_joint_eval_steps_interval_and_early_stopping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data, _ = _tiny_etegrec_setup(tmp_path)

    def _run_mocked_fit(trainer: ETEGRecTrainer, eval_scores: list[float], out_dir: Path):
        scores = iter(eval_scores)
        saved: list[str] = []
        monkeypatch.setattr(trainer, "create_accelerator", lambda: _DummyAccelerator())
        monkeypatch.setattr(trainer, "_train_epoch", lambda **kw: [float(kw["epoch"])])
        monkeypatch.setattr(
            trainer,
            "_run_evaluation",
            lambda *a, **kw: {
                "split": "valid",
                "protocol": "full",
                "loss": None,
                "metrics": {"recall@5": next(scores)},
                "num_batches": 1,
                "data_stats": {},
            },
        )
        monkeypatch.setattr(trainer, "_save_model_checkpoint", lambda m, a, p: saved.append(Path(p).name))
        return trainer.fit(model, data, output_dir=out_dir), saved

    res1, saved1 = _run_mocked_fit(
        ETEGRecTrainer(
            ETEGRecTrainerConfig(
                batch_size=2,
                shuffle=False,
                max_epochs=3,
                eval_steps=2,
                cycle=2,
                monitor="recall@5",
                checkpoint=CheckpointConfig(save_best=True, save_last=True),
                eval=_full_eval_with_metrics(),
            )
        ),
        [0.5, 0.6],
        tmp_path / "eval-steps",
    )
    assert [e["epoch"] for e in res1["train_history"]] == [1, 2, 3]
    assert [e["epoch"] for e in res1["valid_history"]] == [2, 3]
    assert res1["best_epoch"] == 3
    assert saved1.count("best_model.pt") == 2 and saved1.count("last_model.pt") == 3

    res2, _ = _run_mocked_fit(
        ETEGRecTrainer(
            ETEGRecTrainerConfig(
                batch_size=2,
                shuffle=False,
                max_epochs=4,
                eval_steps=2,
                cycle=2,
                monitor="recall@5",
                early_stopping=EarlyStoppingConfig(enabled=True, patience=1, min_delta=0.0),
                checkpoint=CheckpointConfig(save_best=False, save_last=False),
                eval=_full_eval_with_metrics(),
            )
        ),
        [1.0, 0.5],
        tmp_path / "eval-steps-es",
    )
    assert [e["epoch"] for e in res2["train_history"]] == [1, 2, 3, 4]
    assert [e["epoch"] for e in res2["valid_history"]] == [2, 4]
    assert res2["best_epoch"] == 2 and res2["stopped_early"] is True


def test_etegrec_warmup_updates_adapters_before_rqvae_and_alternates(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model, data, _ = _tiny_etegrec_setup(
        tmp_path,
        eval_cfg=_full_eval_with_metrics(),
        num_beams=3,
        eval_topk=(3,),
        adapter_layers=(12,),
        adapter_activation="gelu",
    )
    enc_before = [p.detach().cpu().clone() for p in model.enc_adapter.parameters()]
    dec_before = [p.detach().cpu().clone() for p in model.dec_adapter.parameters()]
    rqvae_before = [p.detach().cpu().clone() for p in model.rqvae_parameters()]

    base_cfg = dict(
        batch_size=2,
        shuffle=False,
        warm_epoch=2,
        cycle=2,
        lr_rec=1e-2,
        lr_id=1e-2,
        rec_code_loss=1.0,
        rec_kl_loss=0.1,
        rec_dec_cl_loss=0.1,
        id_vq_loss=1.0,
        id_kl_loss=0.1,
        id_dec_cl_loss=0.1,
        monitor="recall@5",
        eval=_full_eval_with_metrics(),
    )
    warmup_fit = ETEGRecTrainer(ETEGRecTrainerConfig(max_epochs=2, eval_steps=2, **base_cfg)).fit(
        model, data, output_dir=tmp_path / "warmup"
    )
    assert [e["mode"] for e in warmup_fit["train_history"]] == ["rec", "rec"]
    assert any(not torch.equal(a, b.detach().cpu()) for a, b in zip(enc_before, model.enc_adapter.parameters()))
    assert any(not torch.equal(a, b.detach().cpu()) for a, b in zip(dec_before, model.dec_adapter.parameters()))
    assert all(torch.equal(a, b.detach().cpu()) for a, b in zip(rqvae_before, model.rqvae_parameters()))

    model2 = ETEGRecModel(model.config)
    full_fit = ETEGRecTrainer(ETEGRecTrainerConfig(max_epochs=4, eval_steps=4, **base_cfg)).fit(
        model2, data, output_dir=tmp_path / "full"
    )
    assert [e["mode"] for e in full_fit["train_history"]] == ["rec", "rec", "rqvae", "rec"]


def test_etegrec_e2e_run_joint_finetune_checkpoints_and_loss_logging(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    torch.manual_seed(0)
    model, data, _ = _tiny_etegrec_setup(
        tmp_path,
        eval_cfg=_full_eval_with_metrics(),
        num_beams=3,
        eval_topk=(3,),
        kl_logit_mode="cos",
        kl_tau=0.1,
    )
    out_dir = tmp_path / "e2e"
    trainer = ETEGRecTrainer(
        ETEGRecTrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=2,
            warm_epoch=0,
            cycle=2,
            lr_rec=1e-3,
            lr_id=1e-3,
            rec_code_loss=1.0,
            rec_kl_loss=0.01,
            rec_dec_cl_loss=0.03,
            id_vq_loss=1.0,
            id_code_loss=0.0,
            id_kl_loss=0.0001,
            id_dec_cl_loss=0.0003,
            finetune_enabled=True,
            finetune_epochs=1,
            monitor="recall@5",
            checkpoint=CheckpointConfig(save_best=True, save_last=True),
            eval=_full_eval_with_metrics(),
        )
    )
    loaded_paths: list[Path] = []
    orig_load = trainer._load_model_checkpoint

    def spy_load(m, p):
        loaded_paths.append(Path(p))
        return orig_load(m, p)

    trainer._load_model_checkpoint = spy_load  # type: ignore[method-assign]
    result = trainer.run(model, data, output_dir=out_dir)
    captured = capsys.readouterr().out

    fit_res = result["fit"]
    assert len(fit_res["joint_train_history"]) == 2
    rqvae_entry, rec_entry = fit_res["joint_train_history"]
    assert rqvae_entry["mode"] == "rqvae" and rec_entry["mode"] == "rec"
    assert set(rqvae_entry["loss_parts"]) == {"vq_loss", "recon_loss", "rq_loss", "code_loss", "kl_loss", "dec_cl_loss"}
    assert set(rec_entry["loss_parts"]) == {"code_loss", "kl_loss", "dec_cl_loss"}
    assert rqvae_entry["loss"] == pytest.approx(
        rqvae_entry["vq_loss"] + 0.0001 * rqvae_entry["kl_loss"] + 0.0003 * rqvae_entry["dec_cl_loss"],
        rel=1e-4,
    )
    assert rec_entry["loss"] == pytest.approx(
        rec_entry["code_loss"] + 0.01 * rec_entry["kl_loss"] + 0.03 * rec_entry["dec_cl_loss"],
        rel=1e-4,
    )

    # Checkpoints: joint best loaded before finetune; finetune saves separate best & updates final best for test.
    assert loaded_paths and loaded_paths[0].name == "best_model.pt"
    assert fit_res["joint_checkpoint_paths"]["best"].endswith("best_model.pt")
    assert fit_res["finetune_checkpoint_paths"]["best"].endswith("finetune_best_model.pt")
    assert fit_res["checkpoint_paths"]["best"].endswith("finetune_best_model.pt")
    assert Path(fit_res["joint_checkpoint_paths"]["best"]).exists()
    assert Path(fit_res["checkpoint_paths"]["best"]).exists()
    assert Path(fit_res["checkpoint_paths"]["last"]).exists()
    assert result["test"]["split"] == "test" and "recall@5" in result["test"]["metrics"]

    # Stdout and structured training log contain both modes and all loss components.
    rqvae_line = next(line for line in captured.splitlines() if line.startswith("[etegrec:rqvae] epoch=1/2"))
    for key in ("avg_loss=", "vq_loss=", "recon_loss=", "rq_loss=", "code_loss=", "kl_loss=", "dec_cl_loss=", "num_batches="):
        assert key in rqvae_line
    rec_line = next(line for line in captured.splitlines() if line.startswith("[etegrec:rec] epoch=2/2"))
    for key in ("avg_loss=", "code_loss=", "kl_loss=", "dec_cl_loss=", "num_batches="):
        assert key in rec_line

    log_files = list((out_dir / "logs").glob("*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8")
    for col in ("mode", "code_loss", "kl_loss", "dec_cl_loss", "vq_loss", "recon_loss", "rq_loss", "rqvae", "rec"):
        assert col in log_text
