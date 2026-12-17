# LETTER

> **Paper**: [*Learnable Item Tokenization for Generative Recommendation*](https://arxiv.org/abs/2405.07314) (Wang et al., CIKM 2024)

## Overview

**LETTER** (*LEarnable Tokenizer for generaTivE Recommendation*) is a **generative recommendation** item tokenizer that augments RQ-VAE with two recommendation-specific regularizers:

- **Semantic quantization**: Residual VQ over dense item text embeddings (`sem_emb_file` / `sent_emb_model`) with per-level Sinkhorn regularization (`sk_epsilons`).
- **Collaborative alignment (`cf_loss_weight`)**: Aligns quantized item representations with precomputed collaborative embeddings (`cf_emb_file`, exported via `recbole3.tools.generate_letter_cf_hstu`).
- **Code diversity (`diversity_loss_weight`)**: Encourages balanced utilization across codebook vectors using constrained k-means initialization/regularization.

After training (`LETTERTrainer`), LETTER exports `<output_dir>/<sid_output_file>` keyed by 0-based RecBole item IDs for downstream generative recommenders (`tiger`, `care`, `lcrec`, etc.).

**Code layout**: [`src/recbole3/model/letter/`](../../../src/recbole3/model/letter/) (`config.py`, `data.py`, `layers.py`, `model.py`, `trainer.py`), CLI tool [`generate_letter_cf_hstu.py`](../../../src/recbole3/tools/generate_letter_cf_hstu.py), and [`configs/model/letter.yaml`](../../../configs/model/letter.yaml).

---

## Prerequisites

- Install the `letter` extra (`sentence-transformers`, `k-means-constrained`):
  ```bash
  pip install -e '.[letter]'
  ```
- To generate collaborative item embeddings with HSTU (`tools.generate_letter_cf_hstu`), also install `.[hstu]` (`fbgemm-gpu`).
- Dataset must provide item metadata (`dataset.metadata_mode=sentence`) if auto-generating `sem_emb_file`.

---

## Quick Run

### Stage 1: Export HSTU Collaborative Embeddings (`.pt`)

```bash
python -m recbole3.tools.generate_letter_cf_hstu \
  --cf-emb-file cf_embeddings.pt \
  --embedding-dim 32 \
  dataset=amazon2023_retrieval \
  dataset.category=Musical_Instruments \
  trainer.max_epochs=100 \
  runtime.output_dir=outputs/letter_instruments_cf
```

### Stage 2: Train LETTER Tokenizer and Export `item_sids.json`

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=letter \
  dataset.category=Musical_Instruments \
  model.cf_emb_file=cf_embeddings.pt \
  runtime.output_dir=outputs/letter_instruments
```

---

## Key Configs

Full schema: [`configs/model/letter.yaml`](../../../configs/model/letter.yaml) and [`LETTERConfig`](../../../src/recbole3/model/letter/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.layers` | `[2048, 1024, 512, 256, 128, 64]` | Encoder/decoder MLP hidden dimensions |
| `model.codebook_num` | `4` | Number of residual quantization levels |
| `model.codebook_size` | `[256, 256, 256, 256]` | Per-level codebook sizes |
| `model.codebook_dim` | `32` | Embedding dimension of each codebook vector |
| `model.cf_emb_file` | `cf_embeddings.pt` | Collaborative embedding `.pt` path (resolved relative to `dataset.data_dir`) |
| `model.cf_loss_weight` | `0.01` | Collaborative embedding alignment loss weight |
| `model.diversity_loss_weight` | `0.0001` | Code assignment diversity regularization weight |
| `model.sk_epsilons` | `[0.0, 0.0, 0.0, 0.003]` | Per-level Sinkhorn epsilon (`0.0` disables Sinkhorn on that level) |
| `model.sk_iters` | `50` | Number of Sinkhorn-Knopp optimal-transport iterations |
| `model.sem_emb_file` | `sentence_t5.npy` | Cached item semantic embeddings filename |
| `model.sent_emb_model` | `sentence-transformers/sentence-t5-base` | Fallback SentenceTransformer encoder when `sem_emb_file` is missing |
| `model.sid_collision_handling` | `sinkhorn` | Collision resolution strategy (`sinkhorn` or `extend`) |
| `model.sid_output_file` | `item_sids.json` | Exported SID JSON filename under `runtime.output_dir` |
| `trainer.max_epochs` | `20000` | Maximum training epochs (aligned to upstream LETTER defaults) |
| `trainer.eval_steps` | `2000` | Validation evaluation interval in epochs |
| `trainer.monitor` | `recon_loss` | Monitored validation metric for checkpoint selection |

---

## Notes & Pitfalls

- **Strict codebook requirement**: Upstream LETTER reproduction expects `len(codebook_size) == codebook_num` with every level set to `256` and `codebook_dim` matching `--embedding-dim` from `generate_letter_cf_hstu` (default `32`).
- **CF file is required when `cf_loss_weight > 0`**: Generate `cf_embeddings.pt` via `recbole3.tools.generate_letter_cf_hstu` before running `model=letter`, or pass an absolute/relative path to an existing `.pt` tensor of shape `[num_items, codebook_dim]`.
- **Long default epoch budget**: `configs/model/letter.yaml` uses `max_epochs=20000` (with `early_stopping.enabled=false`) matching upstream LETTER; reduce `trainer.max_epochs` and `trainer.eval_steps` for smoke tests.
