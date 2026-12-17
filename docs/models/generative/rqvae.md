# RQ-VAE

> **Papers**: [*Autoregressive Image Generation using Residual Quantization*](https://arxiv.org/abs/2203.01941) (Lee et al., CVPR 2022) & [*Recommender Systems with Generative Retrieval*](https://arxiv.org/abs/2305.05065) (Rajput et al., NeurIPS 2023)

## Overview

**RQ-VAE** (*Residual Quantized Variational AutoEncoder*) is a **generative recommendation** item tokenizer that compresses dense semantic item embeddings into fixed-length discrete Semantic IDs (SIDs).

- **Encoder–Quantizer–Decoder**: Encodes item semantic embeddings through an MLP (`hidden_sizes`), quantizes residual vectors across `codebook_num` levels (`vq`, `ema`, or `simvq`), and reconstructs the original embedding.
- **Collision resolution & export**: After training (`RQVAETrainer`), exports unique per-item SIDs to `<output_dir>/<sid_output_file>` using either extra-digit extension (`extend`) or iterative Sinkhorn assignment (`sinkhorn`).
- **Downstream compatibility**: Outputs either TIGER/CARE/LC-Rec integer code lists (`sid_output_format=int`) or MiniOneRec token strings (`sid_output_format=minionerec_index`, e.g., `["<a_0>", "<b_1>", ...]`).

**Code layout**: [`src/recbole3/model/rqvae/`](../../../src/recbole3/model/rqvae/) (`config.py`, `data.py`, `layers.py`, `model.py`, `trainer.py`) and [`configs/model/rqvae.yaml`](../../../configs/model/rqvae.yaml).

---

## Prerequisites

- Install the `rqvae` extra (`sentence-transformers`) if auto-generating item text embeddings:
  ```bash
  pip install -e '.[rqvae]'
  ```
- Provide either a precomputed `.npy` embedding file (`model.sem_emb_file`, resolved under `dataset.data_dir`) or a local/Hub SentenceTransformer model (`model.sent_emb_model`) with item text (`dataset.metadata_mode=sentence`).

---

## Quick Run

### 1. Train RQ-VAE and Export Integer SIDs (for TIGER / LC-Rec / CARE)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rqvae \
  dataset.category=Musical_Instruments \
  model.sent_emb_model=sentence-transformers/sentence-t5-base \
  model.sid_output_format=int \
  runtime.output_dir=outputs/rqvae_instruments
```

### 2. Export MiniOneRec Token-Format SIDs (`item.index.json`)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rqvae \
  dataset.category=Musical_Instruments \
  model.sent_emb_model=sentence-transformers/sentence-t5-base \
  model.sid_output_format=minionerec_index \
  model.sid_output_file=item.index.json \
  runtime.output_dir=outputs/rqvae_instruments_minionerec
```

---

## Key Configs

Full schema: [`configs/model/rqvae.yaml`](../../../configs/model/rqvae.yaml) and [`RQVAEConfig`](../../../src/recbole3/model/rqvae/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.hidden_sizes` | `[2048, 1024, 512, 256]` | MLP encoder hidden sizes (mirrored by the decoder) |
| `model.codebook_num` | `4` | Number of residual quantization levels |
| `model.codebook_size` | `512` | Number of codes per quantization level |
| `model.codebook_dim` | `128` | Embedding dimension of each codebook vector |
| `model.vq_type` | `ema` | Vector quantizer variant (`vq`, `ema`, or `simvq`) |
| `model.ema_decay` | `0.99` | Exponential moving average decay rate (used when `vq_type=ema`) |
| `model.beta` | `0.25` | Commitment loss weight |
| `model.sk_epsilon` | `0.003` | Sinkhorn-Knopp optimal-transport regularization coefficient |
| `model.sk_iters` | `50` | Number of Sinkhorn-Knopp iterations during quantization/inference |
| `model.sem_emb_file` | `sentence_t5.npy` | Cached item semantic embeddings `.npy` path |
| `model.sent_emb_model` | `sentence-transformers/sentence-t5-base` | SentenceTransformer encoder used when `sem_emb_file` is missing |
| `model.sem_emb_pca` | `0` | Optional PCA output dimension (`0` keeps full embedding dimension) |
| `model.sid_collision_handling` | `extend` | Resolve duplicate SIDs via extra disambiguation digit (`extend`) or iterative Sinkhorn (`sinkhorn`) |
| `model.sid_output_format` | `int` | Output schema (`int` or `minionerec_index`) |
| `model.sid_output_file` | `item_sids.json` | Exported SID JSON filename under `runtime.output_dir` |
| `trainer.monitor` | `collision_rate` | Monitored tokenizer metric for checkpoint selection |
| `trainer.max_epochs` | `100` | Maximum training epoch budget |

---

## Notes & Pitfalls

- **Local text encoder path**: `configs/model/rqvae.yaml` defaults to `sentence-transformers/sentence-t5-base`; override `model.sent_emb_model` to a local directory when running offline.
- **Codebook capacity vs. catalog size**: For catalogs with ~20k+ items, `3 × 256` often yields high collision rates; the YAML defaults to `codebook_num=4, codebook_size=512` to keep `collision_rate` low.
- **No ranking/retrieval metrics**: `rqvae` is a Stage-1 tokenizer monitored on `collision_rate` (lower is better), producing `<output_dir>/<sid_output_file>` keyed by 0-based RecBole `item_id`s for downstream generative models (`tiger`, `care`, `lcrec`, `minionerec`).
