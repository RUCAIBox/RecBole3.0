"""Reconstruct the two R²ec cohorts from the NeurIPS 2025 supplement's time windows."""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from recbole3.dataset.base import BaseTaskDataset
from recbole3.dataset.config import DatasetConfig, SplitConfig
from recbole3.dataset.parser import BaseDatasetParser, ParsedData
from recbole3.dataset.utils import ITEM_ID, SEEN_ITEM_IDS, USER_ID


_BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"


@dataclass(frozen=True)
class Domain:
    category: str
    start: str
    num_items: int
    sizes: tuple[int, int, int]
    ratings_hash: str
    metadata_hash: str


# Start dates are the first three-month extensions reaching 10,000 valid items.
DOMAINS = {
    "r2ec_instruments": Domain(
        "Musical_Instruments", "2022-04-01", 10320, (27498, 3437, 3438),
        "e1cabe91651102ada04aee6836e6a890cd557386389da6ee9c3c80e8aa507260",
        "26a08fb09c39f9afc0982e7c101967df23a08ccdb0832657a3fe1af89e67c29d",
    ),
    "r2ec_games": Domain(
        "Video_Games", "2021-01-01", 10144, (50801, 6350, 6351),
        "a2bde5f3b945960d161538c200dd87845e6ee471b46da96410dde61613c6901c",
        "ced9696b0874121327a438bfe9d3d01aba45da158e58f94f4920352d75fc1fc9",
    ),
}


def _verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}. Check the Amazon Reviews 2023 source.")


def _asset(root: Path, relative: str, expected: str, *, download: bool) -> Path:
    path = root / Path(relative).name
    if path.exists() or not download:
        _verify(path, expected)
        return path
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        partial = Path(tmp) / path.name
        with urlopen(_BASE + relative, timeout=120) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        _verify(partial, expected)
        partial.replace(path)
    return path


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", html.unescape(text).strip())
    text = re.sub(r" +", " ", re.sub(r"[\n\t]", " ", text))
    return re.sub(r"[^\x00-\x7f]", " ", text)


def _catalog(path: Path, rated: set[str]) -> dict[str, dict]:
    items = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            asin = row["parent_asin"]
            if asin not in rated:
                continue
            title = row.get("title")
            if title is None or "<span id" in title or len(title.split(" ")) > 50:
                continue
            try:
                float(row.get("price"))
            except (TypeError, ValueError):
                continue
            description = row.get("description")
            if isinstance(description, str):
                description = [description]
            items[asin] = {
                "item_id": len(items) + 1,
                "parent_asin": asin,
                "title": _clean(title),
                "description": list(dict.fromkeys(description)) if isinstance(description, list) else [],
                "average_rating": row["average_rating"],
                "rating_number": int(row["rating_number"]),
                "store": _clean(row.get("store") or ""),
                "details": json.dumps(row.get("details") or {}),
            }
    return items


def _from_raw(ratings: Path, metadata: Path, start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = pd.read_csv(ratings, usecols=["user_id", "parent_asin", "timestamp", "rating"])
    dates = pd.to_datetime(reviews["timestamp"], unit="ms")
    reviews = reviews.loc[(dates >= start) & (dates < "2023-10-01")]
    items = _catalog(metadata, set(reviews["parent_asin"]))
    reviews = reviews.loc[reviews["parent_asin"].isin(items)]
    # Preserve user encounter order to break ties exactly as in the supplement.
    by_user = {}
    for event in reviews.itertuples(index=False):
        by_user.setdefault(event.user_id, []).append(event)
    requests = []
    for user, events in by_user.items():
        history = []
        for event in sorted(events, key=lambda row: row.timestamp):
            item = items[event.parent_asin]
            if history:
                requests.append({
                    "user_id": user, "item_id": item["item_id"], "item_title": item["title"],
                    "timestamp": event.timestamp, "rating": event.rating,
                    "history_item_ids": [row[0] for row in history],
                    "history_item_title": [row[1] for row in history],
                    "history_timestamp": [row[2] for row in history],
                    "history_rating": [row[3] for row in history],
                })
            history.append((item["item_id"], item["title"], event.timestamp, event.rating))
            history = history[-20:]
    requests.sort(key=lambda row: row["timestamp"])
    train_end, valid_end = int(len(requests) * 0.8), int(len(requests) * 0.9)
    for index, row in enumerate(requests):
        row["interaction_id"] = index
        row["author_split"] = "train" if index < train_end else "valid" if index < valid_end else "test"
    return pd.DataFrame(requests), pd.DataFrame(items.values())


def load_requests(domain: Domain, cache: Path, source: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if source and (source / "dataset_dict.json").is_file():
        try:
            from datasets import load_from_disk
        except ImportError as exc:
            raise ImportError("Install recbole3[huggingface] to load a prepared R²ec DatasetDict.") from exc
        data = load_from_disk(str(source))
        # Keep nested sequences as lists, including item descriptions for MiniOneRec.
        frames = [pd.DataFrame(data[s].to_dict()).assign(author_split=s) for s in ("train", "valid", "test")]
        records = pd.concat(frames, ignore_index=True).rename(columns={"history_item_id": "history_item_ids"})
        items = pd.DataFrame(data["item_info"].to_dict())
        return records, items.loc[items["item_id"] != 0].copy()

    category = domain.category
    ratings = _asset(source or cache, f"benchmark/5core/rating_only/{category}.csv.gz",
                     domain.ratings_hash, download=source is None)
    metadata = _asset(source or cache, f"raw/meta_categories/meta_{category}.jsonl.gz",
                      domain.metadata_hash, download=source is None)
    return _from_raw(ratings, metadata, domain.start)


AUTHOR_SPLIT = "author_split"
HISTORY_ITEM_IDS = "history_item_ids"
SPLITS = ("train", "valid", "test")


@dataclass(slots=True)
class R2ecDatasetConfig(DatasetConfig):
    download_dir: str = "data/raw"
    source_path: str | None = None
    metadata_mode: str = "fields"
    split: SplitConfig = field(default_factory=lambda: SplitConfig(per_user=False))

    def __post_init__(self) -> None:
        if self.name not in DOMAINS or self.metadata_mode != "fields":
            raise ValueError("R²ec requires a registered domain with metadata_mode='fields'.")
        if self.split != SplitConfig(per_user=False):
            raise ValueError("R²ec uses fixed global chronological splits.")


@dataclass(slots=True)
class R2ecInstrumentsConfig(R2ecDatasetConfig):
    name: str = "r2ec_instruments"


@dataclass(slots=True)
class R2ecGamesConfig(R2ecDatasetConfig):
    name: str = "r2ec_games"


class R2ecParser(BaseDatasetParser):
    config_cls = R2ecDatasetConfig
    config: R2ecDatasetConfig

    @property
    def data_dir(self) -> Path:
        return Path(self.config.download_dir).expanduser() / self.config.name

    def parse(self) -> ParsedData:
        domain = DOMAINS[self.config.name]
        source = Path(self.config.source_path).expanduser() if self.config.source_path else None
        requests, items = load_requests(domain, self.data_dir, source)
        expected = [split for split, size in zip(SPLITS, domain.sizes, strict=True) for _ in range(size)]
        if requests[AUTHOR_SPLIT].tolist() != expected:
            raise ValueError(f"Expected contiguous train/valid/test blocks of sizes {domain.sizes}.")
        if items[ITEM_ID].tolist() != list(range(1, domain.num_items + 1)):
            raise ValueError("Expected the original R²ec catalog in native ID order without padding.")
        if not requests[ITEM_ID].isin(items[ITEM_ID]).all():
            raise ValueError("Target outside the R²ec catalog.")
        if not requests["timestamp"].is_monotonic_increasing:
            raise ValueError("R²ec requests must be in global chronological order.")
        items["author_item_id"] = items[ITEM_ID]
        users = requests[[USER_ID]].drop_duplicates().copy()
        users["author_user_id"] = users[USER_ID]
        return ParsedData(interactions=requests, user_table=users, item_table=items)


class R2ecDataset(BaseTaskDataset):
    """Keep author split order and map each prefix with the same IDs as its target."""

    config_cls = R2ecDatasetConfig
    parser_cls = R2ecParser

    def _load_interactions(self, raw_interactions: pd.DataFrame) -> None:
        records = raw_interactions.copy()
        try:
            records[HISTORY_ITEM_IDS] = [
                tuple(self._item_id_map[item] for item in history)
                for history in records[HISTORY_ITEM_IDS]
            ]
        except KeyError as exc:
            raise ValueError(f"History item outside the R²ec catalog: {exc.args[0]!r}.") from exc
        super()._load_interactions(records)

    def _order_interactions(self, interactions: pd.DataFrame) -> pd.DataFrame:
        return interactions

    def _build_split_frames(self, ordered_interactions: pd.DataFrame):
        if self._require_eval_config().protocol not in {"full", "sampled"}:
            raise ValueError("R²ec requires retrieval evaluation.")
        train, valid, test = (
            ordered_interactions.loc[ordered_interactions[AUTHOR_SPLIT] == split].copy()
            for split in SPLITS
        )
        for frame in (valid, test):
            frame[SEEN_ITEM_IDS] = frame[HISTORY_ITEM_IDS].map(lambda ids: tuple(dict.fromkeys(ids)))
        return (
            train,
            self._maybe_attach_sampled_candidates(valid, split="valid"),
            self._maybe_attach_sampled_candidates(test, split="test"),
        )
