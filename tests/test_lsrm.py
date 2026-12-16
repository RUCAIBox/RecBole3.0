from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from recbole3.dataset import ITEM_ID
from recbole3.evaluation import EvalConfig, MetricSpec
from recbole3.model import HISTORY_ITEM_IDS, LSRMConfig, LSRMModel, LSRMModelDataset, get_model_spec
from recbole3.model.lsrm.data import ITEM_ID_OFFSET, LABEL_IGNORE, LSRMEvalCollator, LSRMTrainCollator
from recbole3.trainer import OptimizerConfig, Trainer, TrainerConfig
from tests.stubs import StubDataset, StubDatasetConfig, full_eval_config


def test_lsrm_registration_dataset_and_collators() -> None:
    spec = get_model_spec("lsrm")
    assert (spec.config_cls, spec.model_cls, spec.model_data_cls) == (LSRMConfig, LSRMModel, LSRMModelDataset)

    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    cfg = LSRMConfig(history_max_length=2)
    lsrm_data = LSRMModelDataset.from_task_dataset(prepared, model_config=cfg)

    # Empty-history train rows are filtered out; remaining train rows have non-empty histories.
    train_frame = lsrm_data.get_train_dataset().frame
    assert len(train_frame) == 2
    assert all(len(h) > 0 for h in train_frame[HISTORY_ITEM_IDS].tolist())

    train_batch = LSRMTrainCollator(cfg, lsrm_data)(train_frame)
    assert train_batch["history_lengths"].tolist() == [1, 1]
    assert train_batch["input_ids"].tolist() == [[0 + ITEM_ID_OFFSET], [4 + ITEM_ID_OFFSET]]
    assert train_batch["labels"].tolist() == [[1 + ITEM_ID_OFFSET], [5 + ITEM_ID_OFFSET]]

    # Multi-length padding + truncation + LABEL_IGNORE on non-final positions.
    mixed = pd.DataFrame(
        [
            {ITEM_ID: 3, HISTORY_ITEM_IDS: (0, 1, 2)},  # truncated to (1, 2)
            {ITEM_ID: 5, HISTORY_ITEM_IDS: (4,)},
        ]
    )
    mixed_batch = LSRMTrainCollator(cfg, lsrm_data)(mixed)
    assert mixed_batch["input_ids"].tolist() == [[2, 3], [5, 0]]
    assert mixed_batch["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert mixed_batch["labels"].tolist() == [[LABEL_IGNORE, 4], [6, LABEL_IGNORE]]

    eval_batch = LSRMEvalCollator(cfg, lsrm_data)(lsrm_data.get_eval_dataset("test").frame)
    assert eval_batch["history_lengths"].tolist() == [2, 2]
    assert eval_batch["input_ids"].shape == (2, 2)


def test_lsrm_forward_loss_backward_and_predict_partial_exclude_mask_no_nan() -> None:
    pytest.importorskip("transformers")
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    cfg = LSRMConfig(history_max_length=4, n_embd=16, n_layer=1, n_head=2, n_inner=32, attn_pdrop=0.0)
    lsrm_data = LSRMModelDataset.from_task_dataset(prepared, model_config=cfg)

    model = LSRMModel(cfg)
    model.ensure_initialized(lsrm_data)
    assert model.gpt2.config.pad_token_id == 0
    assert model.gpt2.config.bos_token_id is None
    assert model.gpt2.config.eos_token_id == lsrm_data.get_num_items() + 1
    model.ensure_initialized(lsrm_data)  # idempotent
    with pytest.raises(ValueError, match="num_items="):
        bad_data = type("_D", (), {"get_num_items": lambda self: 999})()
        model.ensure_initialized(bad_data)

    train_batch = model.build_train_collator(lsrm_data)(lsrm_data.get_train_dataset().frame)
    outputs = model.forward(train_batch)
    loss = model.compute_loss(train_batch, outputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)

    # Regression test: partial exclude_mask (containing False entries) must NEVER produce NaN via (-inf * 0.0).
    model.eval()
    eval_batch = model.build_eval_collator(lsrm_data)(lsrm_data.get_eval_dataset("test").frame)
    with torch.no_grad():
        # Set deterministic known logits so we can assert exact exclusion and ranking.
        orig_forward = model.forward
        seq_len = int(eval_batch["input_ids"].shape[1])
        known_logits = torch.tensor(
            [
                [[0.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 0.0]] * seq_len,
                [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0]] * seq_len,
            ],
            dtype=torch.float32,
        )
        model.forward = lambda batch: {"logits": known_logits.clone()}  # type: ignore[method-assign]
        try:
            exclude_item_ids = torch.tensor([[0, 1, 2], [7, 0, 0]], dtype=torch.long)
            exclude_mask = torch.tensor([[True, True, False], [True, False, False]], dtype=torch.bool)
            full_preds = model.predict(eval_batch, k=3, exclude_item_ids=exclude_item_ids, exclude_mask=exclude_mask)
            # Row 0 excludes items 0 and 1 (keeps item 2 because mask=False) -> top 3 are [2, 3, 4].
            # Row 1 excludes item 7 (keeps item 0 because mask=False) -> top 3 are [6, 5, 4].
            assert full_preds.tolist() == [[2, 3, 4], [6, 5, 4]]

            cands = torch.tensor([[5, 2, 7], [1, 6, 3]], dtype=torch.long)
            sampled_preds = model.predict(eval_batch, k=2, candidate_item_ids=cands)
            assert sampled_preds.tolist() == [[2, 5], [6, 3]]
        finally:
            model.forward = orig_forward  # type: ignore[method-assign]


def test_lsrm_trainer_cpu_smoke(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    eval_cfg = EvalConfig(protocol="full", exclude_history=True, metrics=(MetricSpec(name="recall", ks=(3,)),))
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=eval_cfg)
    cfg = LSRMConfig(history_max_length=4, n_embd=16, n_layer=1, n_head=2, n_inner=32, attn_pdrop=0.0)
    lsrm_data = LSRMModelDataset.from_task_dataset(prepared, model_config=cfg)
    model = LSRMModel(cfg)
    trainer = Trainer(
        TrainerConfig(
            batch_size=2,
            shuffle=False,
            max_epochs=1,
            optimizer=OptimizerConfig(name="AdamW", kwargs={"lr": 1e-3}),
            eval=eval_cfg,
        )
    )

    result = trainer.run(model, lsrm_data, output_dir=tmp_path)
    assert len(result["fit"]["train_history"]) == 1
    assert "recall@3" in result["test"]["metrics"]


def test_lsrm_last_token_projection_matches_full_sequence_loss_grads_and_predict() -> None:
    pytest.importorskip("transformers")
    prepared = StubDataset(StubDatasetConfig()).prepare(eval_config=full_eval_config())
    cfg = LSRMConfig(
        history_max_length=4,
        n_embd=16,
        n_layer=2,
        n_head=2,
        n_inner=32,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    lsrm_data = LSRMModelDataset.from_task_dataset(prepared, model_config=cfg)

    torch.manual_seed(7)
    fast_model = LSRMModel(cfg)
    fast_model.ensure_initialized(lsrm_data)

    ref_model = LSRMModel(cfg)
    ref_model.ensure_initialized(lsrm_data)
    ref_model.load_state_dict(fast_model.state_dict())

    # Mixed sequence lengths to exercise both padding and varying last-token indices.
    mixed = pd.DataFrame(
        [
            {ITEM_ID: 3, HISTORY_ITEM_IDS: (0, 1, 2)},
            {ITEM_ID: 5, HISTORY_ITEM_IDS: (4,)},
            {ITEM_ID: 7, HISTORY_ITEM_IDS: (1, 6)},
        ]
    )
    batch = LSRMTrainCollator(cfg, lsrm_data)(mixed)

    # Fast path: last-token lm_head projection -> 2D logits (B, V).
    fast_outputs = fast_model.forward(batch)
    assert fast_outputs["logits"].shape == (3, lsrm_data.get_num_items() + 2)
    fast_loss = fast_model.compute_loss(batch, fast_outputs)
    fast_loss.backward()

    # Reference path: full-sequence GPT2LMHeadModel forward -> 3D logits (B, L, V).
    ref_full_logits = ref_model.gpt2(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    ).logits
    ref_loss = ref_model.compute_loss(batch, {"logits": ref_full_logits})
    ref_loss.backward()

    # Exact numerical equivalence on logits, loss, and every parameter gradient.
    last_idx = (batch["history_lengths"] - 1).view(-1, 1, 1).expand(-1, 1, ref_full_logits.shape[-1])
    ref_last_logits = ref_full_logits.gather(dim=1, index=last_idx).squeeze(1)
    assert torch.allclose(fast_outputs["logits"], ref_last_logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(fast_loss, ref_loss, atol=1e-6, rtol=1e-6)
    for (name, fast_param), (_, ref_param) in zip(
        fast_model.named_parameters(),
        ref_model.named_parameters(),
        strict=True,
    ):
        assert fast_param.grad is not None and ref_param.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(fast_param.grad, ref_param.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch for {name}"

    # Exact equivalence on full & sampled prediction (with exclusion mask).
    fast_model.eval()
    ref_model.eval()
    eval_batch = LSRMEvalCollator(cfg, lsrm_data)(mixed)
    exclude_ids = torch.tensor([[0, 1], [4, 0], [1, 6]], dtype=torch.long)
    exclude_mask = torch.tensor([[True, True], [True, False], [True, True]], dtype=torch.bool)
    cands = torch.tensor([[2, 3, 5], [0, 5, 7], [2, 4, 7]], dtype=torch.long)
    with torch.no_grad():
        fast_full = fast_model.predict(eval_batch, k=4, exclude_item_ids=exclude_ids, exclude_mask=exclude_mask)
        fast_sampled = fast_model.predict(eval_batch, k=2, candidate_item_ids=cands)

        ref_orig_forward = ref_model.forward
        ref_model.forward = lambda b: {  # type: ignore[method-assign]
            "logits": ref_model.gpt2(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        }
        try:
            ref_full = ref_model.predict(eval_batch, k=4, exclude_item_ids=exclude_ids, exclude_mask=exclude_mask)
            ref_sampled = ref_model.predict(eval_batch, k=2, candidate_item_ids=cands)
        finally:
            ref_model.forward = ref_orig_forward  # type: ignore[method-assign]

    assert fast_full.tolist() == ref_full.tolist()
    assert fast_sampled.tolist() == ref_sampled.tolist()
