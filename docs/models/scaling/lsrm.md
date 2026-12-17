# LSRM

> **Paper**: [*Scaling Law of Large Sequential Recommendation Models*](https://arxiv.org/abs/2311.11351) (Zhang et al., RecSys 2024)

## Overview

**LSRM** (*Large Sequential Recommendation Model*) is a **scaling-based** autoregressive sequential retriever built on a causal GPT-2 Transformer backbone (`GPT2LMHeadModel`):

- **Next-item autoregressive training**: Represents user interaction sequences as shifted item token streams (`ITEM_ID_OFFSET`) and trains with standard causal next-token cross-entropy across every sequence step (ignoring padding positions via `LABEL_IGNORE`).
- **Scaling-friendly Transformer**: Scales smoothly across model width (`n_embd`), depth (`n_layer`), attention heads (`n_head`), and FFN width (`n_inner`) to study parameter and data scaling laws on sequential recommendation.
- **Standard pipeline**: Runs directly through RecBole3.0's standard `Pipeline` + `Trainer` with full or sampled retrieval evaluation.

**Code layout**: [`src/recbole3/model/lsrm/`](../../../src/recbole3/model/lsrm/) (`config.py`, `data.py`, `model.py`) and [`configs/model/lsrm.yaml`](../../../configs/model/lsrm.yaml).

---

## Prerequisites

- Requires `transformers` (for `GPT2Config` / `GPT2LMHeadModel`, e.g., `pip install -e '.[tiger]'` or `pip install transformers`).
- Works on any retrieval dataset (no timestamps or item text required).

---

## Quick Run

### 1. Default Benchmark Run (Amazon 2023)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lsrm \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  runtime.output_dir=outputs/lsrm_instruments
```

### 2. Scaled-Up LSRM Variant

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lsrm \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.n_embd=256 \
  model.n_layer=6 \
  model.n_head=4 \
  model.n_inner=1024 \
  trainer.batch_size=512 \
  runtime.output_dir=outputs/lsrm_instruments_large
```

---

## Key Configs

Full schema: [`configs/model/lsrm.yaml`](../../../configs/model/lsrm.yaml) and [`LSRMConfig`](../../../src/recbole3/model/lsrm/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.history_max_length` | `20` | Maximum recent history length (already aligned with README benchmarks) |
| `model.n_embd` | `64` | GPT-2 hidden embedding width |
| `model.n_layer` | `2` | Number of GPT-2 transformer layers |
| `model.n_head` | `2` | Number of attention heads per layer |
| `model.n_inner` | `256` | Feed-forward inner projection dimension |
| `model.activation_function` | `gelu_new` | GPT-2 FFN activation function |
| `model.resid_pdrop` | `0.5` | Residual connection dropout rate |
| `model.embd_pdrop` | `0.0` | Embedding layer dropout rate |
| `model.attn_pdrop` | `0.5` | Attention weight dropout rate |
| `trainer.batch_size` | `2048` | Training batch size |
| `trainer.max_epochs` | `100` | Maximum training epochs (with `ndcg@10` early stopping, `patience=10`) |
| `trainer.optimizer.kwargs.lr` | `0.001` | `AdamW` learning rate |
| `trainer.eval.protocol` | `full` | Evaluation protocol (full-sort ranking matching the root [README](../../../README.md)) |
| `trainer.eval.exclude_history` | `false` | Whether to mask seen history items during evaluation |

---

## Notes & Pitfalls

- **Large default batch size**: `configs/model/lsrm.yaml` uses `trainer.batch_size=2048` for the small 2-layer / 64-dim config; reduce `trainer.batch_size` (e.g., `256` or `512`) when scaling `n_embd` / `n_layer` or training on large item catalogs to avoid OOM from full-catalog logits.
- **Skip metadata download**: Pass `dataset.metadata_mode=none` since LSRM uses pure item interaction IDs.
- **Head divisibility**: Ensure `model.n_embd` is evenly divisible by `model.n_head`.
