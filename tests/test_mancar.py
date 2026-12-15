from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from recbole3.dataset import ITEM_ID, LABEL, USER_ID, ParsedData
from recbole3.dataset.amazon2023.retrieval import Amazon2023RetrievalParser
from recbole3.model import get_model_spec
from recbole3.model.mancar import ManCARConfig, ManCARModel, ManCARModelDataset
from recbole3.model.mancar.data import ManCARCollator, build_swing
from recbole3.model.mancar.layers import ManCAREncoder
from recbole3.model.mancar.model import _rank_loss
from recbole3.model.sequential import HISTORY_ITEM_IDS
from recbole3.run import compose_config, run_experiment
from recbole3.trainer import Trainer


def test_swing_uses_train_prefixes_and_preserves_provided_histories():
    train = pd.DataFrame({
        USER_ID: [0, 0, 0, 0, 1, 1, 1],
        ITEM_ID: [0, 1, 2, 4, 0, 1, 5],
        LABEL: [1, "1", "0", 1, 1, None, 1],
    })
    config = ManCARConfig(items_per_trigger=1, history_max_length=1)
    item_ids = (2, 5, 1, 3, 6, 4)
    graph = build_swing(train, config, item_ids=item_ids)
    assert set(graph) == {2, 5}
    assert graph[2][0][0] == 5

    explicit = pd.DataFrame({USER_ID: [0, 1], ITEM_ID: [4, 5], HISTORY_ITEM_IDS: [(0, 1), (0, 1)]})
    assert build_swing(explicit, config, item_ids=item_ids) == graph
    catalog = SimpleNamespace(mancar_item_ids=item_ids, neighbors=graph)
    train[HISTORY_ITEM_IDS] = [(), (0,), (1,), (1,), (), (0,), (1,)]
    batch = ManCARCollator(config, catalog, training=True)(train)
    assert batch["history_id"].shape == (7, 50)
    assert batch["history_id"][0].count_nonzero() == 0
    assert batch[ITEM_ID].tolist() == [2, 5, 1, 6, 2, 5, 4]
    assert batch["prompt_ids"][1].tolist() == [0, 0, 0, 5]
    assert batch["neighbor_item_i2i"][1, 0] == 5
    assert ITEM_ID not in ManCARCollator(config, catalog, training=False)(train)


def test_swing_seed_is_independent_of_input_user_order():
    frame = pd.DataFrame({
        USER_ID: [f"user-{i}" for i in range(12)],
        HISTORY_ITEM_IDS: [tuple(range(2 + i % 4)) for i in range(12)],
    })
    config = ManCARConfig(swing_m=3, graph_seed=13)
    ids = (1, 2, 3, 4, 5)
    assert build_swing(frame, config, item_ids=ids) == build_swing(frame.iloc[::-1], config, item_ids=ids)


def test_rank_targets_ignore_padding_and_renormalize():
    logits = torch.tensor([[2.0, 1.0, 3.0]], requires_grad=True)
    target = torch.tensor([[1, 0, 0]])
    torch.testing.assert_close(_rank_loss(logits, target, 1.0), F.cross_entropy(logits, target[:, 0]))
    neighbors = torch.tensor([[1, 2, 0]])
    torch.testing.assert_close(_rank_loss(logits, neighbors, 2.0), _rank_loss(logits, neighbors[:, :2], 2.0))


@pytest.mark.parametrize("steps", [0, 2])
def test_encoder_masks_padding_and_feeds_single_tokens_through_every_layer(steps):
    encoder = ManCAREncoder(ManCARConfig(reason_step=steps, dropout=0.0))
    x = torch.randn(1, 4, 256)
    items = torch.randn(6, 256)
    padding = torch.tensor([[True, True, False, False]])
    seen = []
    first, second = encoder.transformer.layers
    first.register_forward_hook(lambda _, args, out: seen.append(out[0]))

    def check_inputs(_, args):
        state, mask, _ = args
        assert state is seen[-1]
        assert mask.is_floating_point() and mask.shape[-2] == 1
        assert (mask[..., :2] < -1e4).all() and (mask[..., 2:] == 0).all()

    second.register_forward_pre_hook(check_inputs)
    states = encoder(x, padding, items)
    assert [s.size(1) for s in seen] == [4] + [1] * steps
    changed = x.clone()
    changed[:, :2] = torch.randn_like(changed[:, :2])
    torch.testing.assert_close(encoder(changed, padding, items), states)


def test_reference_mode_replays_the_source_attention_and_rank_prior():
    encoder = ManCAREncoder(ManCARConfig(reason_step=1, reference_mode=True)).eval()
    seen = []
    for layer in encoder.transformer.layers:
        layer.register_forward_pre_hook(lambda _, args: seen.append(args[:2]))
    inputs = torch.randn(1, 52, 256)
    padding = torch.tensor([[False, True] + [True] * 48 + [False, False]])
    states = encoder(inputs, padding, torch.randn(3, 256))
    assert states.shape == (1, 2, 256)
    torch.testing.assert_close(seen[0][1].flatten(), padding.float().flatten())
    assert seen[2][0] is seen[3][0]
    assert seen[3][1].flatten().tolist() == [0] + [1] * 50 + [0, 0]
    logits = torch.tensor([[0.0, 1.0]])
    prior = torch.tensor([0.0, -1.0, -2.0]).softmax(0)
    expected = F.kl_div(logits.log_softmax(1)[0, [1, 0, 0]], prior, reduction="sum")
    torch.testing.assert_close(_rank_loss(logits, torch.tensor([[1, 0, 0]]), 1.0, reference_mode=True), expected)


def test_model_refreshes_item_vectors_and_excludes_task_ids():
    with pytest.raises(ValueError, match="reasoning"):
        ManCARModel(ManCARConfig(reason_step=-1))
    catalog = SimpleNamespace(mancar_item_ids=(2, 3, 1), neighbors={}, get_num_items=lambda: 3)
    model = ManCARModel(ManCARConfig(reason_step=1))
    model.ensure_initialized(catalog)
    frame = pd.DataFrame({ITEM_ID: [1], HISTORY_ITEM_IDS: [(0,)]})
    train = model.build_train_collator(catalog)(frame)
    model.eval()
    inputs = model.build_eval_collator(catalog)(frame)
    exclusions = dict(exclude_item_ids=torch.tensor([[0, 1]]), exclude_mask=torch.tensor([[1, 0]]))
    ids = model.predict(inputs, k=4, **exclusions)
    assert set(ids[0, :2].tolist()) == {1, 2}
    assert ids[0, 2:].tolist() == [-1, -1]
    saved = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with torch.no_grad():
        model.item_id_emb.weight[1].add_(1)
    model.train()
    loss = model.compute_loss(train, model(train))
    torch.testing.assert_close(model._item_snapshot, model.item_id_emb.weight)
    loss.backward()
    assert model.item_id_emb.weight.grad.isfinite().all()
    model.eval()
    model.predict(inputs, k=4)
    model.load_state_dict(saved)
    assert model._item_snapshot is None
    torch.testing.assert_close(model.predict(inputs, k=4, **exclusions), ids)


@pytest.mark.parametrize("category", ["Musical_Instruments", "Industrial_and_Scientific"])
def test_mancar_runs_with_shared_amazon_pipeline(tmp_path, monkeypatch, category):
    rows = [
        {USER_ID: user, ITEM_ID: str(item), "timestamp": ts}
        for user, items in (("a", [0, 1, 2, 3, 4]), ("b", [0, 1, 2, 5, 6]))
        for ts, item in enumerate(items)
    ]
    monkeypatch.setattr(
        Amazon2023RetrievalParser,
        "parse",
        lambda self: ParsedData(interactions=pd.DataFrame(rows)),
    )
    cfg = compose_config([
        "dataset=amazon2023_retrieval",
        f"dataset.category={category}",
        "dataset.metadata_mode=none",
        "model=mancar",
        "model.reason_step=1",
        "model.num_layers=1",
        "model.items_per_trigger=3",
        "trainer.max_epochs=1",
        "trainer.batch_size=4",
        "+trainer.dataloader_num_workers=0",
        "runtime.device=cpu",
        f"runtime.output_dir={tmp_path.as_posix()}",
    ])
    spec = get_model_spec("mancar")
    assert spec.model_cls is ManCARModel and spec.trainer_cls is Trainer
    torch.manual_seed(0)
    result = run_experiment(cfg)
    assert math.isfinite(result["fit"]["train_history"][0]["loss"])
    assert "ndcg@10" in result["test"]["metrics"]
    prepared = result["prepared_data"]
    assert result["fit"]["checkpoint_paths"]["best"] is not None
    assert prepared.mancar_item_ids == (1, 2, 3, 4, 6, 5, 7)
    frame = prepared.get_train_dataset().frame
    assert frame[HISTORY_ITEM_IDS].map(len).tolist().count(0) == 2

    # Reusing explicit prefixes must preserve the catalog, including cold items.
    explicit = ManCARModelDataset.from_task_dataset(prepared, model_config=ManCARConfig())
    assert explicit.mancar_item_ids == tuple(range(1, 8))
