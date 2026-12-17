from __future__ import annotations

import gzip
import hashlib
import json
import sys
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from recbole3.dataset.cache import DatasetCache
from recbole3.dataset.config import DatasetConfig
from recbole3.dataset.parser import BaseDatasetParser, ParsedData
from recbole3.dataset.utils import ITEM_ID, USER_ID

from . import utils as amazon2023_utils


@dataclass(slots=True)
class Amazon2023BaseConfig(DatasetConfig):
    name: str = field(default="", metadata={"help": "Amazon 2023 dataset name."})
    download_dir: str = field(default="data/raw", metadata={"help": "Raw Amazon 2023 cache root."})
    processed_dir: str = field(default="data/processed", metadata={"help": "Processed Amazon 2023 cache root."})
    refresh_cache: bool = field(default=False, metadata={"help": "Whether to rebuild parser-managed cache files."})
    category: str = field(default="Books", metadata={"help": "Amazon 2023 category name."})
    kcore: Literal["full", "5core"] = field(
        default="full",
        metadata={"help": "Amazon 2023 review subset to download."},
    )
    metadata_mode: Literal["none", "sentence", "fields"] = field(
        default="sentence",
        metadata={"help": "How to materialize item metadata in the item table."},
    )
    download_source: Literal["huggingface", "modelscope"] = field(
        default="modelscope",
        metadata={"help": "Remote source used to snapshot Amazon 2023 raw data."},
    )
    clean_catalog: bool = field(
        default=False,
        metadata={
            "help": (
                "Filter items without a valid title (<=50 words, no HTML span) or numeric price, "
                "order the item catalog by raw metadata order, and keep only matching reviews."
            )
        },
    )
    source_path: str | None = field(
        default=None,
        metadata={"help": "Optional local directory containing raw gzip files or a pre-saved DatasetDict."},
    )


class Amazon2023BaseParser(BaseDatasetParser):
    """Shared Amazon Reviews 2023 raw, cache, and metadata parser flow."""

    config_cls = Amazon2023BaseConfig
    config: Amazon2023BaseConfig

    def parse(self) -> ParsedData:
        self._validate_source_config()
        if self.config.source_path is not None:
            return self._parse_from_source_path(Path(self.config.source_path).expanduser())
        if not self.config.refresh_cache and self._parsed_cache_exists():
            return self._load_parsed_data()

        self._ensure_raw_snapshot(force=self.config.refresh_cache)
        parsed = self._build_parsed_data()
        self._write_parsed_data(parsed)
        return parsed

    @abstractmethod
    def _build_interactions(self, reviews: pd.DataFrame) -> pd.DataFrame:
        """Build task-specific parser interactions from raw Amazon reviews."""

    def _ensure_raw_snapshot(self, *, force: bool) -> None:
        raw_cache = self._raw_cache()
        raw_cache.get_or_create_frame("reviews.jsonl", self._download_reviews_frame, force=force)
        if self._metadata_enabled():
            refresh_meta = force or (self.config.clean_catalog and self._meta_snapshot_missing_catalog_columns())
            raw_cache.get_or_create_frame("meta.jsonl", self._download_metadata_frame, force=refresh_meta)

    def _meta_snapshot_missing_catalog_columns(self) -> bool:
        meta_path = self._raw_metadata_path()
        if not meta_path.exists() or meta_path.stat().st_size == 0:
            return False
        with meta_path.open("r", encoding="utf-8") as handle:
            first_line = handle.readline().strip()
        if not first_line:
            return False
        try:
            record = json.loads(first_line)
        except json.JSONDecodeError:
            return True
        return "price" not in record

    def _parse_from_source_path(self, source: Path) -> ParsedData:
        if (source / "dataset_dict.json").is_file():
            try:
                from datasets import load_from_disk
            except ImportError as exc:
                raise ImportError("Install recbole3[huggingface] to load a prepared DatasetDict.") from exc
            data = load_from_disk(str(source))
            frames = [pd.DataFrame(data[split].to_dict()).assign(author_split=split) for split in ("train", "valid", "test")]
            records = pd.concat(frames, ignore_index=True).rename(columns={"history_item_id": "history_item_ids"})
            items = pd.DataFrame(data["item_info"].to_dict())
            items = items.loc[items[ITEM_ID] != 0].reset_index(drop=True).copy()
            items["author_item_id"] = items[ITEM_ID]
            if "description" in items.columns and "description_list" not in items.columns:
                items["description_list"] = items["description"].map(
                    lambda val: list(val) if isinstance(val, (list, tuple)) else ([val] if isinstance(val, str) and val else [])
                )
                items["description"] = items["description_list"].map(lambda vals: " ".join(str(v) for v in vals))
            users = records[[USER_ID]].drop_duplicates().reset_index(drop=True).copy()
            users["raw_user_id"] = users[USER_ID]
            return ParsedData(interactions=records, user_table=users, item_table=items)

        ratings_gz = source / f"{self.config.category}.csv.gz"
        meta_gz = source / f"meta_{self.config.category}.jsonl.gz"
        if ratings_gz.is_file() and meta_gz.is_file():
            reviews = pd.read_csv(ratings_gz, usecols=["user_id", "parent_asin", "timestamp", "rating"])
            with gzip.open(meta_gz, "rt", encoding="utf-8") as stream:
                metadata = pd.DataFrame(json.loads(line) for line in stream)
            return self._build_parsed_data_from_frames(reviews, metadata)

        raise FileNotFoundError(
            f"Unsupported source_path '{source}'. Expected either a HuggingFace DatasetDict "
            f"(containing dataset_dict.json) or '{ratings_gz.name}' and '{meta_gz.name}'."
        )

    def _build_parsed_data(self) -> ParsedData:
        reviews = self._load_raw_reviews_frame()
        metadata = self._load_raw_metadata_frame() if self._metadata_enabled() else None
        return self._build_parsed_data_from_frames(reviews, metadata)

    def _build_parsed_data_from_frames(
        self,
        reviews: pd.DataFrame,
        metadata: pd.DataFrame | None,
    ) -> ParsedData:
        reviews = amazon2023_utils.filter_reviews_by_time_window(
            reviews,
            self.config.start_date,
            self.config.end_date,
        )
        if self.config.clean_catalog:
            if metadata is None:
                raise ValueError("clean_catalog=True requires metadata_mode='fields' or 'sentence'.")
            return self._build_clean_catalog_parsed_data(reviews, metadata)

        user_index, item_index = self._build_entity_indexes(reviews)
        interactions = self._build_interactions(reviews)
        user_table = self._build_user_table(user_index)
        item_table = self._build_item_table(item_index, metadata=metadata)
        return ParsedData(interactions=interactions, user_table=user_table, item_table=item_table)

    def _build_clean_catalog_parsed_data(
        self,
        reviews: pd.DataFrame,
        metadata: pd.DataFrame,
    ) -> ParsedData:
        rated = set(reviews["parent_asin"].astype(object).tolist())
        catalog_rows: dict[str, dict[str, Any]] = {}
        for row in metadata.to_dict("records"):
            asin = row.get("parent_asin")
            if asin not in rated:
                continue
            title = row.get("title")
            if title is None or (isinstance(title, float) and pd.isna(title)):
                continue
            title_str = str(title)
            if "<span id" in title_str or len(title_str.split(" ")) > 50:
                continue
            price = row.get("price")
            try:
                price_val = float(price)
            except (TypeError, ValueError):
                continue
            if pd.isna(price_val):
                continue

            raw_description = row.get("description")
            if isinstance(raw_description, str):
                raw_description = [raw_description]
            if isinstance(raw_description, list):
                description_list = list(dict.fromkeys(raw_description))
            else:
                description_list = []

            raw_details = row.get("details")
            if isinstance(raw_details, str):
                details_str = raw_details
            elif raw_details is None or (isinstance(raw_details, float) and pd.isna(raw_details)):
                details_str = "{}"
            else:
                details_str = json.dumps(raw_details)

            avg_rating = row.get("average_rating")
            rating_num = row.get("rating_number")
            catalog_rows[asin] = {
                ITEM_ID: asin,
                "parent_asin": asin,
                "title": amazon2023_utils.clean_catalog_text(title_str),
                "description": " ".join(str(part) for part in description_list),
                "description_list": description_list,
                "metadata_text": amazon2023_utils.build_metadata_text(row),
                "average_rating": float(avg_rating) if avg_rating is not None and not pd.isna(avg_rating) else 0.0,
                "rating_number": int(rating_num) if rating_num is not None and not pd.isna(rating_num) else 0,
                "store": amazon2023_utils.clean_catalog_text(row.get("store") or ""),
                "details": details_str,
            }

        filtered_reviews = reviews.loc[reviews["parent_asin"].isin(catalog_rows)].reset_index(drop=True)
        user_index = pd.Index(pd.unique(filtered_reviews["user_id"]), name=USER_ID)
        interactions = self._build_interactions(filtered_reviews)
        user_table = pd.DataFrame({USER_ID: user_index.astype(object), "raw_user_id": user_index.astype(object)})
        if catalog_rows:
            item_table = pd.DataFrame(catalog_rows.values())
        else:
            item_table = pd.DataFrame(
                columns=[
                    ITEM_ID,
                    "parent_asin",
                    "title",
                    "description",
                    "description_list",
                    "metadata_text",
                    "average_rating",
                    "rating_number",
                    "store",
                    "details",
                ]
            )
        return ParsedData(interactions=interactions, user_table=user_table, item_table=item_table)

    def _build_entity_indexes(self, reviews: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
        user_index = pd.Index(pd.unique(reviews["user_id"]), name=USER_ID)
        item_index = pd.Index(pd.unique(reviews["parent_asin"]), name=ITEM_ID)
        return user_index, item_index

    def _build_user_table(self, user_index: pd.Index) -> pd.DataFrame:
        return pd.DataFrame({USER_ID: user_index.astype(object)})

    def _build_item_table(
        self,
        item_index: pd.Index,
        *,
        metadata: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        item_table = pd.DataFrame({ITEM_ID: item_index.astype(object)})
        if not self._metadata_enabled():
            return item_table
        if self.config.metadata_mode == "fields":
            return self._attach_metadata_fields(item_table, item_index, metadata=metadata)
        return self._attach_metadata_text(item_table, item_index, metadata=metadata)

    def _metadata_enabled(self) -> bool:
        return self.config.metadata_mode in ("sentence", "fields")

    def _attach_metadata_text(
        self,
        item_table: pd.DataFrame,
        item_index: pd.Index,
        *,
        metadata: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        metadata = self._load_raw_metadata_frame() if metadata is None else metadata
        metadata = metadata.loc[metadata["parent_asin"].isin(set(item_index))].copy()
        metadata = metadata.drop_duplicates(subset=["parent_asin"], keep="first")
        metadata["metadata_text"] = metadata.apply(amazon2023_utils.build_metadata_text, axis=1)
        merged = item_table.merge(
            metadata.loc[:, ["parent_asin", "metadata_text"]],
            how="left",
            left_on=ITEM_ID,
            right_on="parent_asin",
        ).drop(columns=["parent_asin"])
        merged["metadata_text"] = merged["metadata_text"].fillna("")
        return merged

    def _attach_metadata_fields(
        self,
        item_table: pd.DataFrame,
        item_index: pd.Index,
        *,
        metadata: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Attach individual metadata columns and a combined text field to the item table."""
        metadata = self._load_raw_metadata_frame() if metadata is None else metadata
        metadata = metadata.loc[metadata["parent_asin"].isin(set(item_index))].copy()
        metadata = metadata.drop_duplicates(subset=["parent_asin"], keep="first")
        # Clean title using feature_to_sentence which handles list/str types
        metadata["title"] = metadata["title"].apply(amazon2023_utils.feature_to_sentence)
        # Build combined description from categories, features, and description
        metadata["description"] = metadata.apply(
            lambda row: " ".join(filter(None, [
                amazon2023_utils.feature_to_sentence(row.get("categories", "")),
                amazon2023_utils.feature_to_sentence(row.get("features", "")),
                amazon2023_utils.feature_to_sentence(row.get("description", "")),
            ])).strip(),
            axis=1,
        )
        metadata["metadata_text"] = metadata.apply(amazon2023_utils.build_metadata_text, axis=1)
        keep_cols = ["parent_asin", "title", "description", "metadata_text"]
        for extra_col in ("average_rating", "rating_number", "store", "details"):
            if extra_col in metadata.columns:
                keep_cols.append(extra_col)
        merged = item_table.merge(
            metadata[keep_cols],
            how="left",
            left_on=ITEM_ID,
            right_on="parent_asin",
        ).drop(columns=["parent_asin"])
        merged["title"] = merged["title"].fillna("")
        merged["description"] = merged["description"].fillna("")
        merged["metadata_text"] = merged["metadata_text"].fillna("")
        return merged

    def _load_parsed_data(self) -> ParsedData:
        return self._parsed_cache().read_parsed()

    def _write_parsed_data(self, parsed: ParsedData) -> None:
        self._parsed_cache().write_parsed(parsed)

    def _parsed_cache_exists(self) -> bool:
        return self._parsed_cache().parsed_exists()

    def _download_reviews_frame(self) -> pd.DataFrame:
        reviews = self._load_remote_subset(f"{self.config.kcore}_rating_only_{self.config.category}")
        return amazon2023_utils.dataset_to_frame(reviews, amazon2023_utils.AMAZON2023_REVIEW_COLUMNS)

    def _download_metadata_frame(self) -> pd.DataFrame:
        metadata = self._load_remote_subset(f"raw_meta_{self.config.category}")
        return amazon2023_utils.dataset_to_frame(
            metadata,
            amazon2023_utils.AMAZON2023_REQUIRED_META_COLUMNS,
            optional_columns=amazon2023_utils.AMAZON2023_OPTIONAL_META_COLUMNS,
        )

    def _load_remote_subset(self, subset_name: str) -> Any:
        if self.config.download_source == "huggingface":
            loader = self._resolve_remote_loader("load_huggingface_dataset")
            return loader(
                amazon2023_utils.AMAZON2023_DATASET_ID,
                subset_name,
                split="full",
                cache_dir=str(self._hf_cache_dir()),
                trust_remote_code=True,
            )
        if self.config.download_source == "modelscope":
            loader = self._resolve_remote_loader("load_modelscope_dataset")
            return loader(
                amazon2023_utils.AMAZON2023_DATASET_ID,
                subset_name,
                split="full",
                trust_remote_code=True,
            )
        raise ValueError(f"Unsupported download_source '{self.config.download_source}'.")

    @staticmethod
    def _resolve_remote_loader(name: str) -> Any:
        utils_loader = getattr(amazon2023_utils, name)
        package = sys.modules.get("recbole3.dataset.amazon2023")
        package_loader = getattr(package, "__dict__", {}).get(name) if package is not None else None
        original_loader = amazon2023_utils.ORIGINAL_LOADERS[name]
        if package_loader is not None and package_loader is not original_loader and package_loader is not utils_loader:
            return package_loader
        return utils_loader

    def _validate_source_config(self) -> None:
        if self.config.category not in amazon2023_utils.AMAZON2023_AVAILABLE_CATEGORIES:
            raise ValueError(
                f"Category '{self.config.category}' is not available. "
                f"Available categories: {', '.join(amazon2023_utils.AMAZON2023_AVAILABLE_CATEGORIES)}"
            )
        if self.config.kcore == "5core" and self.config.category in amazon2023_utils.AMAZON2023_UNSUPPORTED_5CORE_CATEGORIES:
            raise ValueError(f"Category '{self.config.category}' does not provide 5-core reviews.")
        if self.config.metadata_mode not in {"none", "sentence", "fields"}:
            raise ValueError(f"Unsupported metadata_mode '{self.config.metadata_mode}'.")
        if self.config.download_source not in {"huggingface", "modelscope"}:
            raise ValueError(f"Unsupported download_source '{self.config.download_source}'.")
        if self.config.clean_catalog and not self._metadata_enabled():
            raise ValueError("clean_catalog=True requires metadata_mode='fields' or 'sentence'.")

    def _raw_root_dir(self) -> Path:
        return Path(self.config.download_dir) / "amazon2023" / self.config.download_source / self.config.category / self.config.kcore

    def _parsed_root_dir(self) -> Path:
        base = (
            Path(self.config.processed_dir)
            / self.config.name
            / self.config.download_source
            / self.config.category
            / self.config.kcore
            / self.config.metadata_mode
        )
        if self.config.start_date is None and self.config.end_date is None and not self.config.clean_catalog:
            return base
        key_payload = json.dumps(
            {
                "start_date": self.config.start_date,
                "end_date": self.config.end_date,
                "clean_catalog": self.config.clean_catalog,
            },
            sort_keys=True,
        )
        suffix_parts: list[str] = []
        if self.config.start_date or self.config.end_date:
            suffix_parts.append(f"{self.config.start_date or 'min'}_to_{self.config.end_date or 'max'}")
        if self.config.clean_catalog:
            suffix_parts.append("clean")
        digest = hashlib.sha1(key_payload.encode("utf-8")).hexdigest()[:8]
        return base / f"{'__'.join(suffix_parts)}__{digest}"

    @property
    def data_dir(self) -> Path:
        """Return the root directory for processed data files."""
        return self._parsed_root_dir()

    def _hf_cache_dir(self) -> Path:
        return Path(self.config.download_dir) / "_hf_cache" / "amazon2023"

    def _raw_cache(self) -> DatasetCache:
        return DatasetCache(self._raw_root_dir())

    def _parsed_cache(self) -> DatasetCache:
        return DatasetCache(self._parsed_root_dir())

    def _raw_reviews_path(self) -> Path:
        return self._raw_cache().path("reviews.jsonl")

    def _raw_metadata_path(self) -> Path:
        return self._raw_cache().path("meta.jsonl")

    def _interactions_path(self) -> Path:
        return self._parsed_cache().path("interactions.jsonl")

    def _users_path(self) -> Path:
        return self._parsed_cache().path("users.jsonl")

    def _items_path(self) -> Path:
        return self._parsed_cache().path("items.jsonl")

    def _load_raw_reviews_frame(self) -> pd.DataFrame:
        return self._raw_cache().read_frame(
            "reviews.jsonl",
            required=True,
            description="Amazon 2023 reviews snapshot",
        )

    def _load_raw_metadata_frame(self) -> pd.DataFrame:
        return self._raw_cache().read_frame(
            "meta.jsonl",
            required=True,
            description="Amazon 2023 metadata snapshot",
        )

    def _load_interactions(self) -> pd.DataFrame:
        return self._parsed_cache().read_frame("interactions.jsonl")


__all__ = [
    "Amazon2023BaseConfig",
    "Amazon2023BaseParser",
]
