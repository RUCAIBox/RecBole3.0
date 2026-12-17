# RankMixer

> **Paper**: [*RankMixer: Scaling Up Ranking Models in Industrial Recommenders*](https://arxiv.org/abs/2507.15551) (Zhu et al., CIKM 2025)

## Overview

**RankMixer** is a **scaling-based** CTR / point-wise ranking architecture built around hardware-efficient token mixing and per-token feed-forward blocks:

- **Feature tokenization**: Embeds `num_features` hashed categorical feature fields (`hash_size`, `embedding_dim`) and projects them into per-field tokens of width `num_features * dim_multiplier`.
- **Stacked RankMixer blocks (`num_layers`)**: Alternates `TokenMix` (multi-head cross-token channel rearrangement with optional residual `LayerNorm`, `use_add_norm`) and per-token FFNs (`ffn_multiplier`), followed by an MLP head (`mix_hidden_dims`) outputting click probabilities.
- **Custom CTR pipeline**: `RankMixerPipeline` loads point-wise train/valid/test splits directly from `avazu_ctr` and evaluates with the `labeled` ranking protocol (`auc`, `logloss`, optional `gauc`).

**Code layout**: [`src/recbole3/model/rankmixer/`](../../../src/recbole3/model/rankmixer/) (`config.py`, `data.py`, `model.py`, `pipeline.py`) and [`configs/model/rankmixer.yaml`](../../../configs/model/rankmixer.yaml).

---

## Prerequisites

- No optional extras required (pure PyTorch + core RecBole3.0 dependencies).
- Local Avazu CTR CSV splits (`train.csv`, `valid.csv`, `test.csv`) configured under `dataset=avazu_ctr`.

---

## Quick Run

### 1. Train & Evaluate RankMixer on Avazu CTR

```bash
python -m recbole3.run \
  dataset=avazu_ctr \
  model=rankmixer \
  dataset.train_path=data/avazu/train.csv \
  dataset.valid_path=data/avazu/valid.csv \
  dataset.test_path=data/avazu/test.csv \
  runtime.output_dir=outputs/rankmixer_avazu
```

### 2. Scaled-Up RankMixer Variant

```bash
python -m recbole3.run \
  dataset=avazu_ctr \
  model=rankmixer \
  dataset.train_path=data/avazu/train.csv \
  dataset.valid_path=data/avazu/valid.csv \
  dataset.test_path=data/avazu/test.csv \
  model.embedding_dim=32 \
  model.dim_multiplier=4 \
  model.num_layers=4 \
  trainer.batch_size=4096 \
  runtime.output_dir=outputs/rankmixer_avazu_large
```

---

## Key Configs

Full schema: [`configs/model/rankmixer.yaml`](../../../configs/model/rankmixer.yaml) and [`RankMixerConfig`](../../../src/recbole3/model/rankmixer/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.num_features` | `22` | Number of tabular input feature fields |
| `model.feature_columns` | `[feature_0, ..., feature_21]` | Ordered list of tabular feature column names |
| `model.hash_size` | `1000000` | Feature hashing vocabulary size (must match `dataset.hash_size`) |
| `model.embedding_dim` | `16` | Per-field embedding width |
| `model.dim_multiplier` | `2` | Token-width multiplier (`num_features * dim_multiplier`) |
| `model.num_layers` | `2` | Number of RankMixer layers |
| `model.num_heads` | `null` | Token-mixing head count (`null` defaults to `num_features`) |
| `model.use_add_norm` | `true` | Whether to apply residual LayerNorm around mixing blocks |
| `model.ffn_multiplier` | `4` | Per-token FFN hidden expansion ratio |
| `model.mix_hidden_dims` | `[256, 128, 64, 32]` | Hidden dimensions of the final prediction MLP head |
| `model.dropout` | `0.2` | Dropout rate applied in the mixing and prediction layers |
| `trainer.eval.protocol` | `labeled` | Point-wise labeled CTR/ranking evaluation protocol |
| `trainer.eval.metrics` | `[{name: auc}, {name: logloss}]` | Reported point-wise evaluation metrics (`auc`, `logloss`) |
| `trainer.monitor` | `auc` | Monitored validation metric for early stopping and checkpointing |

---

## Notes & Pitfalls

- **`hash_size` must match the dataset parser**: Keep `model.hash_size` equal to `dataset.hash_size` (both default to `1000000`); otherwise out-of-range hashed indices will raise an embedding index error.
- **Ranking-only (`labeled` protocol)**: `RankMixerPipeline` targets tabular CTR datasets (`dataset=avazu_ctr`), not sequential retrieval datasets (`amazon2023_retrieval`).
- **Large embedding table VRAM**: A `hash_size=1,000,000` table with `embedding_dim=32` takes ~128 MB in FP32 (plus Adam optimizer states); adjust `hash_size` and `embedding_dim` according to GPU memory.
