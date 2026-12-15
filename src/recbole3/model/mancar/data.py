"""Train-only Swing neighborhoods and ManCAR prompts."""

# Adapted from FuCongResearchSquad/ManCAR at 0a259aa (MIT, see __init__.py).

from __future__ import annotations

import heapq
import itertools
import math
import random
from collections import defaultdict

import pandas as pd
import torch

from recbole3.dataset import ITEM_ID, LABEL, USER_ID
from recbole3.model.base import BaseCollator, ModelDatasets
from recbole3.model.sequential import BaseSequentialModelDataset, HISTORY_ITEM_IDS

from .config import ManCARConfig
from .layers import MAX_ITEM_SEQ_LEN


class ManCARModelDataset(BaseSequentialModelDataset):
    def _build_model_datasets(self, *, model_config: ManCARConfig) -> ModelDatasets:
        train = self.get_train_dataset().frame
        if HISTORY_ITEM_IDS in train:
            # Explicit prefixes already refer to a fixed catalog, including cold items.
            self.mancar_item_ids = tuple(range(1, self.get_num_items() + 1))
        else:
            # The sequence exporter numbers items in order of first appearance.
            order = dict.fromkeys(
                item
                for split in (self.get_train_dataset(), self.get_eval_dataset("valid"), self.get_eval_dataset("test"))
                for item in split.frame[ITEM_ID]
            )
            order.update(dict.fromkeys(range(self.get_num_items())))
            item_ids = [0] * self.get_num_items()
            for source_id, task_id in enumerate(order, start=1):
                item_ids[task_id] = source_id
            self.mancar_item_ids = tuple(item_ids)
        self.neighbors = build_swing(train, model_config, item_ids=self.mancar_item_ids)
        return super()._build_model_datasets(model_config=model_config)


def _train_histories(train: pd.DataFrame) -> pd.Series:
    """Longest training prefix per user, before truncating model inputs."""
    if HISTORY_ITEM_IDS in train:
        lengths = train[HISTORY_ITEM_IDS].map(len)
        longest = lengths.groupby(train[USER_ID]).idxmax()
        return train.loc[longest].set_index(USER_ID)[HISTORY_ITEM_IDS]

    # Chronological rows include the last training target, which is not
    # part of that user's last training prefix.
    prefixes = train.loc[train[USER_ID].duplicated(keep="last")]
    if LABEL in prefixes:
        labels = prefixes[LABEL]
        prefixes = prefixes.loc[labels.isna() | pd.to_numeric(labels).gt(0)]
    return prefixes.groupby(USER_ID)[ITEM_ID].agg(list)


def build_swing(train: pd.DataFrame, config: ManCARConfig, *, item_ids: tuple[int, ...]) -> dict:
    """Alibaba Swing with seeded sampling of common users."""
    if train.empty:
        return {}
    histories = {
        user: [item_ids[int(item)] for item in history]
        for user, history in _train_histories(train).items()
    }
    baskets = {user: set(items) for user, items in histories.items()}
    users_by_item = defaultdict(set)
    for user, items in baskets.items():
        for item in items:
            users_by_item[item].add(user)

    rng = random.Random(config.graph_seed)
    user_weights = {}
    scores = defaultdict(float)
    for items in histories.values():
        for i, j in itertools.combinations(items, 2):
            common = sorted(users_by_item[i] & users_by_item[j])
            if len(common) > config.swing_m:
                common = rng.sample(common, config.swing_m)
            score = 0.0
            if len(common) >= config.swing_min_u:
                for u, v in itertools.combinations(common, 2):
                    pair = (u, v) if u < v else (v, u)
                    if pair not in user_weights:
                        a, b = baskets[u], baskets[v]
                        scale = (len(a) + config.swing_alpha1) ** config.swing_beta
                        scale *= (len(b) + config.swing_alpha1) ** config.swing_beta
                        user_weights[pair] = 1.0 / scale / (len(a & b) + config.swing_alpha2)
                    score += 2.0 * user_weights[pair]
            scores[min(i, j), max(i, j)] += score / math.sqrt(len(users_by_item[j]))

    neighbors = defaultdict(list)
    for (i, j), score in scores.items():
        neighbors[i].append((score, j))
        neighbors[j].append((score, i))
    return {
        item: [(j, score) for score, j in heapq.nlargest(config.swing_topk, pairs)]
        for item, pairs in neighbors.items()
    }


class ManCARCollator(BaseCollator):
    def __init__(self, config: ManCARConfig, prepared_data: ManCARModelDataset, *, training: bool):
        super().__init__(config, prepared_data)
        self.training = training
        self.item_ids = torch.tensor(prepared_data.mancar_item_ids, dtype=torch.long)

    def _neighbors(self, item: int, count: int) -> list[int]:
        ids = [i for i, _ in self.prepared_data.neighbors.get(item, ())[:count]]
        return ids + [0] * (count - len(ids))

    def __call__(self, records: pd.DataFrame) -> dict[str, torch.Tensor]:
        history = torch.zeros((len(records), MAX_ITEM_SEQ_LEN), dtype=torch.long)
        for row, prefix in enumerate(records[HISTORY_ITEM_IDS]):
            ids = [int(i) for i in prefix[-MAX_ITEM_SEQ_LEN:]]
            if any(i < 0 or i >= len(self.item_ids) for i in ids):
                raise ValueError("History ID outside item vocabulary.")
            if ids:
                history[row, -len(ids):] = self.item_ids[ids]

        triggers = history[:, -self.config.trigger_num:].tolist()
        prompts = [
            [neighbor for item in row for neighbor in self._neighbors(item, self.config.items_per_trigger)]
            for row in triggers
        ]
        batch = {"history_id": history, "prompt_ids": torch.tensor(prompts, dtype=torch.long)}
        if self.training:
            targets = torch.tensor(records[ITEM_ID].to_numpy(), dtype=torch.long)
            if ((targets < 0) | (targets >= len(self.item_ids))).any():
                raise ValueError("Invalid target item.")
            batch[ITEM_ID] = self.item_ids[targets]
            batch["neighbor_item_i2i"] = torch.tensor([self._neighbors(row[-1], 10) for row in triggers])
        return batch
