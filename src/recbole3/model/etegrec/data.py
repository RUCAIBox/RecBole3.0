from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from recbole3.config import instantiate_dataclass
from recbole3.dataset import ITEM_ID
from recbole3.model.base import BaseCollator, ModelConfig, ModelDatasets
from recbole3.model.etegrec.config import ETEGRecConfig
from recbole3.model.sequential import HISTORY_ITEM_IDS, BaseSequentialModelDataset


class ETEGRecModelDataset(BaseSequentialModelDataset):
    """Model-side dataset that adds sequential histories for ETEGRec."""

    semantic_embeddings: torch.Tensor

    def _build_model_datasets(self, *, model_config: ModelConfig) -> ModelDatasets[Any, Any]:
        if not isinstance(model_config, ETEGRecConfig):
            model_config = instantiate_dataclass(ETEGRecConfig, model_config)
        self.semantic_embeddings = load_semantic_embeddings(
            model_config.semantic_emb_file,
            data_dir=_parser_data_dir(self._parser, model_config.semantic_emb_file),
            num_items=int(self.get_num_items()),
            semantic_hidden_size=int(model_config.semantic_hidden_size),
            sem_emb_pca=int(model_config.sem_emb_pca),
            sem_emb_whiten=bool(model_config.sem_emb_whiten),
            item_table=self.get_item_table(),
            text_field=str(model_config.text_field),
            sent_emb_model=str(model_config.sent_emb_model),
            sent_emb_batch_size=int(model_config.sent_emb_batch_size),
        )
        datasets = super()._build_model_datasets(model_config=model_config)
        train_frame = datasets.train_dataset.frame
        keep_mask = train_frame[HISTORY_ITEM_IDS].map(lambda history: len(history or ()) > 0)
        return ModelDatasets(
            train_dataset=type(datasets.train_dataset)(train_frame.loc[keep_mask].reset_index(drop=True)),
            valid_dataset=datasets.valid_dataset,
            test_dataset=datasets.test_dataset,
        )


class ETEGRecTrainCollator(BaseCollator):
    """Collate sequential records into ETEGRec history/target batches."""

    config: ETEGRecConfig

    def __init__(self, config: ETEGRecConfig, prepared_data: ETEGRecModelDataset):
        super().__init__(config, prepared_data)
        self.history_max_length = _normalize_history_max_length(config.history_max_length)

    def __call__(self, feature_records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        rows = _records(feature_records)
        histories = [_history_tokens(row, history_max_length=self.history_max_length) for row in rows]
        input_ids = _pad_histories(histories)
        return {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(0),
            "targets": torch.tensor([[int(row[ITEM_ID]) + 1] for row in rows], dtype=torch.long),
        }


class ETEGRecEvalCollator(BaseCollator):
    """Collate sequential evaluation records into ETEGRec generation batches."""

    config: ETEGRecConfig

    def __init__(self, config: ETEGRecConfig, prepared_data: ETEGRecModelDataset):
        super().__init__(config, prepared_data)
        self.history_max_length = _normalize_history_max_length(config.history_max_length)

    def __call__(self, feature_records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        rows = _records(feature_records)
        histories = [_history_tokens(row, history_max_length=self.history_max_length) for row in rows]
        input_ids = _pad_histories(histories)
        return {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(0),
        }


def _records(feature_records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(feature_records, pd.DataFrame):
        return feature_records.to_dict("records")
    return list(feature_records)


def _history_tokens(record: Mapping[str, Any], *, history_max_length: int | None) -> list[int]:
    history = tuple(int(item_id) for item_id in (record.get(HISTORY_ITEM_IDS) or ()))
    if history_max_length is not None:
        history = history[-history_max_length:]
    # RecBole task data uses 0-based remapped item ids. ETEGRec reserves token
    # 0 for padding, so model-side item tokens are shifted by one.
    return [item_id + 1 for item_id in history]


def _pad_histories(histories: Sequence[Sequence[int]]) -> torch.Tensor:
    max_length = max((len(history) for history in histories), default=0)
    max_length = max(max_length, 1)
    input_ids = torch.zeros((len(histories), max_length), dtype=torch.long)
    for row_index, history in enumerate(histories):
        if history:
            input_ids[row_index, : len(history)] = torch.tensor(history, dtype=torch.long)
    return input_ids


def _normalize_history_max_length(history_max_length: int | None) -> int | None:
    if history_max_length is None:
        return None
    value = int(history_max_length)
    if value <= 0:
        raise ValueError("ETEGRecConfig.history_max_length must be None or a positive integer.")
    return value


def _apply_pca_transform(
    embeddings: np.ndarray,
    *,
    pca_dim: int,
    whiten: bool,
) -> np.ndarray:
    from sklearn.decomposition import PCA

    num_items, raw_dim = int(embeddings.shape[0]), int(embeddings.shape[1])
    max_components = min(num_items, raw_dim)
    if pca_dim > max_components:
        raise ValueError(
            "ETEGRec sem_emb_pca cannot exceed min(num_items, raw_embedding_dim). "
            f"Got sem_emb_pca={pca_dim} for shape {(num_items, raw_dim)}."
        )
    pca = PCA(n_components=int(pca_dim), whiten=bool(whiten), svd_solver="full", random_state=42)
    transformed = pca.fit_transform(embeddings.astype(np.float64, copy=False))
    return transformed.astype(np.float32, copy=False)


def _generate_text_embeddings(
    item_table: pd.DataFrame,
    *,
    num_items: int,
    text_field: str,
    sent_emb_model: str,
    batch_size: int,
) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Auto-generating ETEGRec text embeddings requires `sentence-transformers`. "
            "Install it or provide a precomputed `model.semantic_emb_file`."
        ) from exc

    texts = [""] * int(num_items)
    for idx in range(len(item_table)):
        row = item_table.iloc[idx]
        item_id = int(row.get(ITEM_ID, idx))
        if 0 <= item_id < int(num_items):
            value = row.get(text_field, "")
            texts[item_id] = "" if value is None or pd.isna(value) else str(value)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(sent_emb_model, device=device)
    embeddings = encoder.encode(
        texts,
        convert_to_numpy=True,
        batch_size=int(batch_size),
        show_progress_bar=True,
        device=device,
    )
    return np.asarray(embeddings, dtype=np.float32)


def load_semantic_embeddings(
    semantic_emb_file: str,
    *,
    data_dir: Path | None = None,
    num_items: int,
    semantic_hidden_size: int,
    sem_emb_pca: int = 0,
    sem_emb_whiten: bool = True,
    item_table: pd.DataFrame | None = None,
    text_field: str = "metadata_text",
    sent_emb_model: str = "",
    sent_emb_batch_size: int = 32,
) -> torch.Tensor:
    if not str(semantic_emb_file or "").strip():
        raise ValueError("ETEGRecConfig.semantic_emb_file must point to a semantic embedding .npy file.")
    path = _resolve_semantic_embedding_path(semantic_emb_file, data_dir=data_dir)
    if path.exists():
        embeddings = np.load(path)
    elif str(sent_emb_model or "").strip() and item_table is not None:
        embeddings = _generate_text_embeddings(
            item_table,
            num_items=int(num_items),
            text_field=str(text_field),
            sent_emb_model=str(sent_emb_model),
            batch_size=int(sent_emb_batch_size),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
    else:
        raise FileNotFoundError(f"ETEGRec semantic_emb_file does not exist: {path}")

    if embeddings.ndim != 2:
        raise ValueError(f"ETEGRec semantic embeddings must be a 2D array, got shape {embeddings.shape}.")
    if int(embeddings.shape[0]) != int(num_items):
        raise ValueError(
            "ETEGRec semantic embeddings must contain one row per remapped item id. "
            f"Expected {num_items} rows, got {int(embeddings.shape[0])}."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("ETEGRec semantic embeddings contain NaN or infinite values.")

    if int(sem_emb_pca) > 0:
        embeddings = _apply_pca_transform(
            embeddings,
            pca_dim=int(sem_emb_pca),
            whiten=bool(sem_emb_whiten),
        )
        if not np.isfinite(embeddings).all():
            raise ValueError("ETEGRec PCA-transformed semantic embeddings contain NaN or infinite values.")
    elif int(embeddings.shape[1]) != int(semantic_hidden_size):
        raise ValueError(
            "ETEGRec semantic embedding dimension does not match model.semantic_hidden_size. "
            f"Expected {semantic_hidden_size}, got {int(embeddings.shape[1])}."
        )
    return torch.as_tensor(embeddings, dtype=torch.float32)


def _load_semantic_embeddings(
    semantic_emb_file: str,
    *,
    data_dir: Path | None = None,
    num_items: int,
    semantic_hidden_size: int,
) -> torch.Tensor:
    return load_semantic_embeddings(
        semantic_emb_file,
        data_dir=data_dir,
        num_items=num_items,
        semantic_hidden_size=semantic_hidden_size,
    )


def _resolve_semantic_embedding_path(semantic_emb_file: str, *, data_dir: Path | None = None) -> Path:
    path = Path(semantic_emb_file)
    if path.is_absolute() or path.parent != Path("."):
        return path
    if data_dir is not None:
        return data_dir / path
    return path


def _parser_data_dir(parser: Any, semantic_emb_file: str) -> Path | None:
    if not str(semantic_emb_file or "").strip():
        return None
    path = Path(semantic_emb_file)
    if path.is_absolute() or path.parent != Path("."):
        return None
    return Path(parser.data_dir)


__all__ = [
    "ETEGRecEvalCollator",
    "ETEGRecModelDataset",
    "ETEGRecTrainCollator",
    "load_semantic_embeddings",
]
