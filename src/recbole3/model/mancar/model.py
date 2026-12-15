"""Fixed-step ManCAR retrieval using the shared RecBole trainer."""

# Adapted from FuCongResearchSquad/ManCAR at 0a259aa (MIT, see __init__.py).

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from recbole3.dataset import ITEM_ID
from recbole3.model.base import BaseRetrievalModel

from .config import ManCARConfig
from .data import ManCARCollator, ManCARModelDataset
from .layers import MAX_ITEM_SEQ_LEN, ManCAREncoder


def _rank_loss(logits: torch.Tensor, support: torch.Tensor, gamma: float, *, reference_mode=False) -> torch.Tensor:
    """KL to the ranked target and its Swing neighbors."""
    rank = torch.arange(support.size(1), device=logits.device, dtype=torch.float)
    prior = (-rank / gamma).expand_as(support)
    if not reference_mode:
        prior = prior.masked_fill(support == 0, -torch.inf)
    weights = F.softmax(prior, dim=1)
    log_prob = logits.gather(1, support) - torch.logsumexp(logits, dim=1, keepdim=True)
    return (weights * (weights.clamp_min(1e-12).log() - log_prob)).sum(dim=1).mean()


class ManCARModel(BaseRetrievalModel):
    def __init__(self, config: ManCARConfig):
        super().__init__(config)
        if not hasattr(nn, "RMSNorm"):
            raise ImportError("ManCAR requires PyTorch 2.4 or later.")
        if config.embedding_dim != 256:
            raise ValueError("ManCAR requires embedding_dim=256.")
        if not 1 <= config.history_max_length <= MAX_ITEM_SEQ_LEN:
            raise ValueError("ManCAR requires history_max_length between 1 and 50.")
        if not 1 <= config.trigger_num <= MAX_ITEM_SEQ_LEN or config.items_per_trigger < 1:
            raise ValueError("Invalid ManCAR prompt size.")
        if config.reason_step < 0 or config.temperature <= 0 or config.num_layers < 1:
            raise ValueError("Invalid ManCAR reasoning configuration.")
        self.register_buffer("_task_to_model", None, persistent=False)
        self.register_buffer("_model_to_task", None, persistent=False)
        self.register_buffer("_item_snapshot", None, persistent=False)

    def ensure_initialized(self, prepared_data: ManCARModelDataset) -> None:
        if self._task_to_model is not None:
            return
        self._task_to_model = torch.tensor(prepared_data.mancar_item_ids, dtype=torch.long)
        self._model_to_task = torch.cat((torch.tensor([-1]), self._task_to_model.argsort()))
        dim = self.config.embedding_dim
        self.item_id_emb = nn.Embedding(prepared_data.get_num_items() + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(MAX_ITEM_SEQ_LEN + 2, dim, padding_idx=0)
        self.encoder = ManCAREncoder(self.config)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def train(self, mode: bool = True):
        # The source runner uses a detached catalog per epoch. Always
        # refresh it at the next train/eval boundary or after a reload.
        self._item_snapshot = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self._item_snapshot = None
        return super().load_state_dict(*args, **kwargs)

    def build_train_collator(self, prepared_data: ManCARModelDataset) -> ManCARCollator:
        return ManCARCollator(self.config, prepared_data, training=True)

    def build_eval_collator(self, prepared_data: ManCARModelDataset) -> ManCARCollator:
        return ManCARCollator(self.config, prepared_data, training=False)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self._item_snapshot is None:
            self._item_snapshot = self.item_id_emb.weight.detach().clone()
        history, prompts = batch["history_id"], batch["prompt_ids"]
        positions = (history != 0).long().cumsum(dim=1).masked_fill(history == 0, 0)
        history_embs = self.item_id_emb(history) + self.pos_emb(positions)
        inputs = torch.cat((self.item_id_emb(prompts), history_embs), dim=1)
        padding = torch.cat((prompts, history), dim=1).eq(0)
        states = self.encoder(inputs, padding, self._item_snapshot)
        return {"states": states}

    def compute_loss(self, batch: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]) -> torch.Tensor:
        states = outputs["states"]
        targets = batch[ITEM_ID]
        support = torch.cat((targets[:, None], batch["neighbor_item_i2i"]), dim=1)
        steps = states.size(1)
        loss = states.new_zeros(())
        for step in range(steps):
            # Score each step once for both the rank prior and progressive CE.
            logits = states[:, step] @ self._item_snapshot.T
            scale = self.config.temperature * (step + 1) ** 2
            ce = F.cross_entropy(logits / scale, targets)
            kl = _rank_loss(logits, support, steps - step, reference_mode=self.config.reference_mode)
            loss = loss + kl + self.config.pl_weight * ce / steps
        return loss

    @torch.no_grad()
    def predict(
        self,
        model_inputs: dict[str, torch.Tensor],
        *,
        k: int,
        candidate_item_ids: torch.Tensor | None = None,
        exclude_item_ids: torch.Tensor | None = None,
        exclude_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if candidate_item_ids is not None:
            raise ValueError("ManCAR supports full-catalog evaluation only.")
        final = self.forward(model_inputs)["states"][:, -1]
        scores = final @ self._item_snapshot.T
        scores[:, 0] = -torch.inf
        if exclude_item_ids is not None:
            ids = exclude_item_ids.to(scores.device)
            valid = (ids >= 0) & (ids < len(self._task_to_model))
            if exclude_mask is not None:
                valid &= exclude_mask.to(scores.device).bool()
            rows = torch.arange(len(scores), device=scores.device)[:, None].expand_as(ids)
            scores[rows[valid], self._task_to_model[ids[valid]]] = -torch.inf
        count = min(k, len(self._task_to_model))
        values, ids = scores.topk(count, dim=1)
        ids = self._model_to_task[ids].masked_fill(~torch.isfinite(values), -1)
        return F.pad(ids, (0, k - count), value=-1)
