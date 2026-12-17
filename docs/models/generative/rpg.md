# RPG

> **Paper**: [*Generating Long Semantic IDs in Parallel for Recommendation*](https://arxiv.org/abs/2506.05781) (Hou et al., KDD 2025)

## Overview

**RPG** (*Recommendation with Parallel Semantic ID Generation*) is a **generative recommendation** model that represents each item as a long multi-codebook Semantic ID (e.g., 32 codebooks via OPQ/PQ) and predicts all code positions in parallel:

- **Automatic OPQ/PQ tokenization**: If `semantic_id_file` is empty, `rpg/tokenizer.py` automatically encodes item metadata (SentenceTransformer or OpenAI embeddings, optional PCA to `sent_emb_pca`), fits Faiss OPQ/PQ (`n_codebook=32`, `codebook_size=256`), and writes a fingerprinted cache under `<data_dir>/rpg/`.
- **Parallel-prediction GPT-2 backbone**: Encodes user item histories through a lightweight GPT-2 backbone (`n_embd=448`, 2 layers, 4 heads) and predicts per-codebook distributions in parallel with residual prediction heads and InfoNCE temperature `temperature`.
- **Full or graph-constrained decoding**: Supports exact full-catalog scoring (`use_decoding_graph=false`) or RPG's graph-constrained propagation decoding (`use_decoding_graph=true`, `num_beams`, `n_edges`, `propagation_steps`).

**Code layout**: [`src/recbole3/model/rpg/`](../../../src/recbole3/model/rpg/) (`config.py`, `tokenizer.py`, `data.py`, `model.py`, `trainer.py`) and [`configs/model/rpg.yaml`](../../../configs/model/rpg.yaml).

---

## Prerequisites

- Requires `transformers` (for `GPT2Model`).
- When auto-generating OPQ/PQ Semantic IDs (`semantic_id_file=""`), also install:
  - `faiss-cpu` (or `faiss-gpu` if `opq_use_gpu=true`)
  - `sentence-transformers` (or `openai` if using OpenAI embeddings via `model.openai_api_key`)
- Dataset metadata (`dataset.metadata_mode=sentence` or `fields`) unless providing `model.semantic_id_file` or `model.semantic_embedding_file`.

---

## Quick Run

### 1. End-to-End Run (Auto-Build OPQ Semantic IDs + Train + Evaluate)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rpg \
  dataset.category=Musical_Instruments \
  model.max_item_seq_len=20 \
  trainer.eval.exclude_history=false \
  runtime.output_dir=outputs/rpg_instruments
```

### 2. Enable Graph-Constrained Decoding

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rpg \
  dataset.category=Musical_Instruments \
  model.max_item_seq_len=20 \
  model.use_decoding_graph=true \
  model.num_beams=50 \
  model.n_edges=50 \
  model.propagation_steps=3 \
  runtime.output_dir=outputs/rpg_instruments_graph
```

---

## Key Configs

Full schema: [`configs/model/rpg.yaml`](../../../configs/model/rpg.yaml) and [`RPGConfig`](../../../src/recbole3/model/rpg/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.semantic_id_file` | `""` | Optional precomputed raw OPQ SID JSON path (auto-generated and cached when empty) |
| `model.semantic_embedding_file` | `""` | Optional precomputed `.npy` item embeddings path (auto-generated when empty) |
| `model.sent_emb_model` | `sentence-transformers/sentence-t5-base` | Text encoder used to extract item embeddings for OPQ tokenization |
| `model.sent_emb_pca` | `128` | PCA output dimension applied before OPQ quantization |
| `model.n_codebook` | `32` | Long Semantic ID length (number of OPQ sub-quantizers). Compare `16` and `32` codebooks. |
| `model.codebook_size` | `256` | Number of codes per OPQ codebook |
| `model.opq_use_gpu` | `false` | Whether to accelerate Faiss OPQ training on GPU |
| `model.max_item_seq_len` | `20` | Maximum history length (aligned with README benchmarks) |
| `model.n_embd` | `448` | GPT-2 backbone hidden width (must be divisible by `n_head`) |
| `model.n_layer` | `2` | Number of GPT-2 backbone layers |
| `model.n_head` | `4` | Number of attention heads per layer |
| `model.n_inner` | `1024` | GPT-2 feed-forward inner dimension |
| `model.temperature` | `0.03` | Softmax temperature for parallel code prediction. Try `0.03`, `0.05`, or `0.07`. |
| `model.use_decoding_graph` | `false` | Whether to enable graph-constrained decoding during inference |
| `model.num_beams` | `50` | Beam width for graph-constrained decoding |
| `model.n_edges` | `50` | Number of neighbor edges per node in the decoding graph |
| `model.propagation_steps` | `3` | Number of graph propagation steps during decoding |
| `trainer.max_epochs` | `150` | Maximum training epochs (cosine step-scheduled `AdamW`, `lr=0.001`, `eval_batch_size=32`) |
| `trainer.warmup_steps` | `500` | Linear learning-rate warmup steps. Compare `200` and `500` warmup steps. |
| `trainer.max_grad_norm` | `1.0` | Gradient clipping norm |

---

## Notes & Pitfalls

- **Raw OPQ codes only**: When providing an external `model.semantic_id_file`, values must be raw integer codes in `[0, codebook_size)` (pre-offset token IDs are rejected).
- **Safe fingerprinted caching**: Leave `model.semantic_id_cache_file=""` so RPG automatically fingerprints caches by `(sent_emb_model, n_codebook, codebook_size, sent_emb_pca, semantic_embedding_file)` and avoids stale cache reuse. In multi-GPU DDP, rank 0 builds the cache while other ranks wait up to `semantic_id_wait_timeout_seconds`.
- **Sequence length key name**: RPG uses `model.max_item_seq_len` (default `20`), not `model.history_max_length`; both `max_item_seq_len=20` and `trainer.eval.exclude_history=false` align with the root [README](../../../README.md) benchmarks.
