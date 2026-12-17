# HSTU

> **Paper**: [*Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations*](https://arxiv.org/abs/2402.17152) (Zhai et al., ICML 2024)

## Overview

**HSTU** (*Hierarchical Sequential Transduction Unit*) is a **scaling-based** sequential retrieval model designed for long user interaction histories with relative temporal attention:

- **Pointwise aggregated SiLU attention**: Replaces standard softmax self-attention with gated SiLU attention over jagged sequences powered by `fbgemm-gpu`, enriched with bucketed relative position and relative time biases (`num_time_buckets`).
- **Autoregressive supervision**: `HSTUModelDataset` builds timestamped prefix histories (`history_item_ids`, `history_timestamps`); `HSTUModel` shifts real item IDs internally by `ITEM_ID_OFFSET=1` (reserving `0` for padding) and trains with either sampled softmax (`num_negatives > 0`) or exact full-catalog cross-entropy (`num_negatives <= 0`).
- **Reusable backbone**: Runs through RecBole3.0's standard `Pipeline` + `Trainer`, and also serves as the collaborative embedding / candidate backbone for `letter`, `etegrec`, `llmrank`, and `rearec`.

**Code layout**: [`src/recbole3/model/hstu/`](../../../src/recbole3/model/hstu/) (`config.py`, `data.py`, `model.py`) and [`configs/model/hstu.yaml`](../../../configs/model/hstu.yaml).

---

## Prerequisites

- Install the `hstu` extra (`fbgemm-gpu`):
  ```bash
  pip install -e '.[hstu]'
  ```
- Requires a retrieval dataset with `timestamp` columns (e.g., `amazon2023_retrieval`, `amazon2014_retrieval`, `ml100k_retrieval`).

---

## Quick Run

### 1. Standard Benchmark Run (Amazon 2023)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=hstu \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.history_max_length=20 \
  trainer.max_epochs=100 \
  trainer.eval.exclude_history=false \
  runtime.output_dir=outputs/hstu_instruments
```

### 2. Full-Softmax HSTU (Exact Catalog Cross-Entropy)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=hstu \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.history_max_length=20 \
  model.embedding_dim=256 \
  model.attention_dim=64 \
  model.linear_hidden_dim=64 \
  model.num_negatives=-1 \
  trainer.max_epochs=100 \
  trainer.eval.exclude_history=false \
  runtime.output_dir=outputs/hstu_instruments_fullce
```

---

## Key Configs

Full schema: [`configs/model/hstu.yaml`](../../../configs/model/hstu.yaml) and [`HSTUConfig`](../../../src/recbole3/model/hstu/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.history_max_length` | `20` | Maximum history length (aligned with README benchmarks) |
| `model.embedding_dim` | `64` | Item embedding and hidden representation width |
| `model.num_layers` | `4` | Number of stacked HSTU blocks |
| `model.num_heads` | `2` | Number of attention heads per HSTU block |
| `model.attention_dim` | `32` | Per-head Q/K attention dimension |
| `model.linear_hidden_dim` | `32` | Per-head V/U linear projection output dimension |
| `model.input_dropout_rate` | `0.5` | Dropout rate applied to input item embeddings |
| `model.linear_dropout_rate` | `0.5` | Dropout rate applied to linear output projections |
| `model.attn_dropout_rate` | `0.0` | Dropout rate applied to attention weights |
| `model.temperature` | `0.05` | Retrieval logit softmax temperature |
| `model.normalize_embeddings` | `true` | Whether to L2-normalize user and item embeddings before scoring |
| `model.num_time_buckets` | `128` | Number of relative time-delta buckets |
| `model.num_negatives` | `512` | Negatives per position for sampled softmax (`<= 0` switches to exact full-catalog CE) |
| `trainer.max_epochs` | `100` | Maximum training epochs (aligned with README benchmarks) |
| `trainer.batch_size` | `128` | Training batch size |
| `trainer.eval.exclude_history` | `false` | Whether to mask seen history items during evaluation (aligned with README benchmarks) |

---

## Notes & Pitfalls

- **Quick smoke runs**: `configs/model/hstu.yaml` defaults to `trainer.max_epochs=100` with early stopping (`patience=10`); override `trainer.max_epochs=1` for smoke tests.
- **Timestamps required**: `HSTUModelDataset` raises `ValueError` on datasets lacking a `timestamp` column.
- **Faster dataset loading**: HSTU is purely ID+timestamp based; pass `dataset.metadata_mode=none` to skip item metadata downloads.
- **No `fbgemm-gpu` on CPU-only machines**: HSTU's jagged attention requires a CUDA-compatible `fbgemm-gpu` build (`pip install -e '.[hstu]'`).
