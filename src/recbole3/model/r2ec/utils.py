"""Catalog similarity and single-target metrics, adapted from RRec (MIT, see __init__.py)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.nn.functional import normalize


class Similarity:
    def __init__(self, config):
        if config.similarity_type != "dot":
            raise ValueError("R²ec uses dot-product similarity.")
        self.normalize = config.similarity_normalization
        self.temp = config.similarity_temperature

    def __call__(self, users, items):
        users = users.to(items.dtype)
        if self.normalize:
            users, items = normalize(users, dim=-1), normalize(items, dim=-1)
        return torch.matmul(users, items.t()) / self.temp


def calculate_metrics(logits, labels, cutoff):
    """Return one DCG contribution and hit flag per rank, also used in RecPO rewards."""
    cutoff = min(cutoff, logits.size(-1))
    if labels.ndim == logits.ndim - 1:
        labels = labels.unsqueeze(-1)
    if labels.shape != (*logits.shape[:-1], 1):
        raise ValueError("Each R²ec query requires exactly one target.")
    hits = logits.topk(cutoff, dim=-1).indices.eq(labels)
    ranks = torch.arange(2, cutoff + 2, dtype=torch.float32, device=labels.device)
    return torch.where(hits, 1.0 / torch.log2(ranks), 0), hits


class RankingMetrics:
    """Accumulate the original full-catalog, single-target metrics by request."""

    def __init__(self):
        self.count = 0
        self.totals = {}

    def __call__(self, eval_pred, compute_result=False):
        logits = torch.as_tensor(eval_pred.predictions)
        labels = torch.as_tensor(eval_pred.label_ids, device=logits.device).reshape(-1)
        keep = labels.ne(-100)
        labels = labels[keep]
        logits = logits.reshape(-1, logits.size(-1))[keep]
        if torch.isnan(logits).any() or (labels < 0).any() or (labels >= logits.size(-1)).any():
            raise ValueError("Invalid R²ec catalog scores or target IDs.")
        dcg, hits = calculate_metrics(logits, labels, 20)
        for k in (5, 10, 20):
            for name, values in (("ndcg", dcg), ("hit_rate", hits)):
                key = f"{name}@{k}"
                self.totals[key] = self.totals.get(key, 0) + values[:, :k].sum(1).sum().item()
        self.count += labels.numel()
        if compute_result:
            if not self.count:
                raise ValueError("Empty R²ec evaluation split.")
            result = {key: value / self.count for key, value in self.totals.items()}
            self.totals.clear()
            self.count = 0
            return result


def selected_metrics(state) -> dict:
    """Pair validation and test scores at the same validation-selected step."""
    if not state.best_model_checkpoint or state.best_metric is None:
        raise RuntimeError("RecPO did not select a validation checkpoint.")
    step = int(Path(state.best_model_checkpoint.replace("\\", "/")).name.rsplit("-", 1)[-1])
    checks = [(row["step"], row["eval_valid_ndcg@10"]) for row in state.log_history
              if "eval_valid_ndcg@10" in row]
    if not checks or max(checks, key=lambda x: x[1])[0] != step or step > state.global_step:
        raise RuntimeError("Checkpoint is not the validation NDCG@10 winner.")
    history = {}
    for entry in state.log_history:
        if entry.get("step") == step:
            history.update(entry)
    result = {"selected_step": step, "observed_step": state.global_step, "source": "in_training"}
    for split in ("valid", "test"):
        metrics = {}
        for k in (5, 10):
            for name, source in (("ndcg", "ndcg"), ("recall", "hit_rate")):
                value = history.get(f"eval_{split}_{source}@{k}")
                if value is None or not 0 <= value <= 1:
                    raise RuntimeError(f"Missing or invalid {split} {source}@{k} at step {step}.")
                metrics[f"{name}@{k}"] = value
        result[split] = {"metrics": metrics}
    if not math.isclose(result["valid"]["metrics"]["ndcg@10"], state.best_metric, abs_tol=1e-8):
        raise RuntimeError("Saved checkpoint and validation selection metric disagree.")
    return result


def rollout_weights(model):
    """Merge each LoRA delta on a copy to avoid changing frozen BF16 parameters."""
    from peft.tuners.lora.layer import Linear

    layers = {
        f"{name}.base_layer.weight": layer
        for name, layer in model.named_modules() if isinstance(layer, Linear)
    }
    if not layers:
        raise ValueError("Expected standard LoRA projections for R²ec.")
    for name, value in model.state_dict().items():
        if any(part in name for part in (model.prefix, "original_module", "extra_head", "item_embedding")):
            continue
        if name in layers:
            layer = layers[name]
            if layer.merged or layer.disable_adapters:
                raise ValueError(f"Expected active unmerged LoRA at {name}.")
            value = value.clone()
            for adapter in layer.active_adapters:
                if adapter in layer.lora_A:
                    value.add_(layer.get_delta_weight(adapter))
        key = name.removeprefix("base_model.model.").replace(".base_layer", "")
        yield key.replace("modules_to_save.default.", ""), value
