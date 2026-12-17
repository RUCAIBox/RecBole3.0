# LRURec

> **Paper**: [*Linear Recurrent Units for Sequential Recommendation*](https://arxiv.org/abs/2310.02367) (Yue et al., WSDM 2024)

## Overview

**LRURec** is a lightweight sequential retrieval model based on stacked **Linear Recurrent Unit (LRU)** blocks and feed-forward layers. In RecBole3.0, it serves both as a standalone sequential recommender and as the **Stage-1 candidate retriever** for [`llamarec`](llamarec.md):

- **Complex-diagonal linear recurrence**: Replaces quadratic self-attention with fast diagonal linear recurrent layers initialized with eigenvalue radii in `[r_min, r_max]`, enabling long history modeling (`history_max_length=200` on ML-100K) with parallel scan training and $O(1)$ per-step recurrence.
- **Candidate export (`LRURecTrainer`)**: Evaluates `recall@k`, `ndcg@k`, and `mrr@k` and writes top-`candidate_topk` candidate lists (and optional full score matrices) to `<output_dir>/<candidate_filename>` (default `retrieved.pkl`) for direct consumption by `llamarec`.

**Code layout**: [`src/recbole3/model/lrurec/`](../../../src/recbole3/model/lrurec/) (`config.py`, `data.py`, `model.py`, `trainer.py`) and [`configs/model/lrurec.yaml`](../../../configs/model/lrurec.yaml).

---

## Prerequisites

- No optional extras required (pure PyTorch + core RecBole3.0 dependencies).
- Works on any retrieval dataset (`amazon2023_retrieval`, `amazon2014_retrieval`, `ml100k_retrieval`); no timestamps or item metadata required.

---

## Quick Run

### 1. Train LRURec on Amazon 2023 and Export `retrieved.pkl`

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lrurec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.history_max_length=20 \
  trainer.eval.exclude_history=false \
  runtime.output_dir=outputs/lrurec_instruments
```

### 2. Train LRURec on MovieLens-100K (LlamaRec Stage-1 Setup)

```bash
python -m recbole3.run \
  dataset=ml100k_retrieval \
  model=lrurec \
  dataset.mapping_source=/path/to/ml-100k/dataset.pkl \
  runtime.output_dir=outputs/lrurec_ml100k
```

---

## Key Configs

Full schema: [`configs/model/lrurec.yaml`](../../../configs/model/lrurec.yaml) and [`LRURecConfig`](../../../src/recbole3/model/lrurec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.history_max_length` | `20` | Max sequence length (set `200` for upstream ML-100K reproduction) |
| `model.hidden_size` | `64` | Item embedding and LRU hidden width |
| `model.num_blocks` | `2` | Number of stacked LRU + FFN blocks |
| `model.dropout` | `0.4` | Embedding and FFN dropout rate |
| `model.attention_dropout` | `0.4` | LRU projection dropout rate |
| `model.r_min` | `0.8` | Minimum initial LRU eigenvalue radius controlling memory decay |
| `model.r_max` | `0.99` | Maximum initial LRU eigenvalue radius controlling memory decay |
| `model.sliding_window_size` | `1.0` | Training sliding-window stride as a fraction of `history_max_length` |
| `trainer.batch_size` | `16` | Training batch size (`AdamW`, `lr=0.001`, `max_grad_norm=5.0`) |
| `trainer.max_epochs` | `500` | Maximum training epochs |
| `trainer.validation_interval_steps` | `500` | Number of training steps between validation checks |
| `trainer.candidate_filename` | `retrieved.pkl` | Candidate artifact filename written under `runtime.output_dir` for `llamarec` |
| `trainer.candidate_topk` | `20` | Number of top candidates exported per user in `retrieved.pkl` |
| `trainer.save_full_score_matrix` | `false` | Whether to also save the full catalog score matrix alongside top-K candidates |
| `trainer.eval.exclude_history` | `false` | Aligned with the root [README](../../../README.md) benchmark table |

---

## Notes & Pitfalls

- **Optional full score matrices**: `trainer.save_full_score_matrix` defaults to `false` to avoid multi-GB dumps on large catalogs; enable `trainer.save_full_score_matrix=true` only when full `[num_eval_users, num_items]` score matrices are explicitly needed.
- **Step-based validation interval**: `LRURecTrainer` runs validation every `trainer.validation_interval_steps` optimizer steps (default `500`), monitored on `recall@10`.
- **Direct handoff to `llamarec`**: Pass `<output_dir>/retrieved.pkl` directly to `model=llamarec model.auto_stage1=false model.retrieved_path=<output_dir>/retrieved.pkl`.
