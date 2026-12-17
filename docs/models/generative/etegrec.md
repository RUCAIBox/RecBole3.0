# ETEGRec

> **Paper**: [*Generative Recommender with End-to-End Learnable Item Tokenization*](https://arxiv.org/abs/2409.05546) (Liu et al., SIGIR 2025)

## Overview

**ETEGRec** (*Generative Recommender with End-to-End Learnable Item Tokenization*) is a **generative recommendation** model that jointly optimizes an RQ-VAE item tokenizer and a T5 encoder-decoder recommender through alternating updates, discrete KL alignment, and decoder contrastive alignment, followed by optional recommender-only finetuning.

A standard end-to-end run has three stages:

1. **Stage 1 — Item Embeddings**: Either export collaborative item embeddings from a trained HSTU model via `recbole3.tools.generate_etegrec_cf_hstu`, or auto-encode item text via `model.sent_emb_model` (with optional PCA via `model.sem_emb_pca`).
2. **Stage 2 — Standalone RQ-VAE Pretraining**: Pretrain the RQ-VAE tokenizer with `recbole3.tools.pretrain_etegrec_rqvae` to produce `best_collision_model.pth`.
3. **Stage 3 — Joint Alternating Training & Finetuning**: Train `model=etegrec` via `recbole3.run` (single GPU or multi-GPU DDP via `accelerate launch`).

**Code layout**: [`src/recbole3/model/etegrec/`](../../../src/recbole3/model/etegrec/) (`config.py`, `data.py`, `vq.py`, `layers.py`, `model.py`, `trainer.py`, `pretrain_rqvae.py`, `pretrain_trainer.py`), CLI tools [`generate_etegrec_cf_hstu.py`](../../../src/recbole3/tools/generate_etegrec_cf_hstu.py) & [`pretrain_etegrec_rqvae.py`](../../../src/recbole3/tools/pretrain_etegrec_rqvae.py), and config [`configs/model/etegrec.yaml`](../../../configs/model/etegrec.yaml).

---

## Prerequisites

- Install the `etegrec` extra (`transformers>=4.39,<6.0`):
  ```bash
  pip install -e '.[etegrec]'
  ```
- For Stage 1 HSTU collaborative embeddings, also install `.[hstu]` (`fbgemm-gpu`).
- For text-embedding auto-generation (`model.sent_emb_model`), also install `sentence-transformers` (e.g., `.[rqvae]`).

---

## Quick Run

### Stage 1: Export HSTU Collaborative Embeddings (Optional if Using Text Embeddings)

```bash
python -m recbole3.tools.generate_etegrec_cf_hstu \
  --semantic-emb-file etegrec_hstu_emb_256.npy \
  --embedding-dim 256 \
  dataset=amazon2023_retrieval \
  dataset.category=Musical_Instruments \
  model.history_max_length=20 \
  trainer.max_epochs=100 \
  trainer.eval.exclude_history=false \
  runtime.output_dir=outputs/etegrec_demo/stage1_hstu
```

### Stage 2: Pretrain Standalone RQ-VAE

```bash
python -m recbole3.tools.pretrain_etegrec_rqvae \
  --output-dir outputs/etegrec_demo/stage2_rqvae \
  dataset=amazon2023_retrieval \
  dataset.category=Musical_Instruments \
  model.semantic_emb_file=etegrec_hstu_emb_256.npy \
  model.semantic_hidden_size=256 \
  model.kmeans_init=true \
  model.sk_epsilons='[0.0,0.0,0.003]' \
  +trainer.rqvae_pretrain_epochs=5000 \
  +trainer.rqvae_pretrain_eval_step=50
```

### Stage 3: Joint Alternating Training + Finetuning + Test

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=etegrec \
  dataset.category=Musical_Instruments \
  model.semantic_emb_file=etegrec_hstu_emb_256.npy \
  model.semantic_hidden_size=256 \
  model.rqvae_path=outputs/etegrec_demo/stage2_rqvae/best_collision_model.pth \
  model.history_max_length=20 \
  model.num_layers=4 \
  model.num_decoder_layers=4 \
  model.d_ff=1024 \
  model.num_heads=6 \
  model.adapter_layers='[256]' \
  model.adapter_activation=gelu \
  model.kl_tau=0.1 \
  model.kl_logit_mode=cos \
  trainer.max_epochs=200 \
  trainer.warm_epoch=10 \
  trainer.cycle=2 \
  trainer.rec_kl_loss=0.01 \
  trainer.rec_dec_cl_loss=0.03 \
  trainer.id_kl_loss=0.0001 \
  trainer.id_dec_cl_loss=0.0003 \
  trainer.finetune_enabled=true \
  trainer.eval.exclude_history=false \
  runtime.output_dir=outputs/etegrec_demo/stage3_etegrec
```

---

## Key Configs

Full schema: [`configs/model/etegrec.yaml`](../../../configs/model/etegrec.yaml) and [`ETEGRecConfig` / `ETEGRecTrainerConfig`](../../../src/recbole3/model/etegrec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.semantic_emb_file` | `""` | Precomputed `.npy` item embeddings (bare filenames resolve under `dataset.data_dir`) |
| `model.semantic_hidden_size` | `256` | Raw item semantic embedding dimension |
| `model.sent_emb_model` | `""` | Optional SentenceTransformer encoder used to auto-generate embeddings when `semantic_emb_file` is missing |
| `model.sem_emb_pca` | `0` | Optional PCA output dimension applied to item embeddings (`0` disables PCA) |
| `model.rqvae_path` | `""` | Pretrained RQ-VAE checkpoint from Stage 2 (`best_collision_model.pth`) |
| `model.num_emb_list` | `[256, 256, 256]` | Per-level RQ-VAE codebook sizes |
| `model.code_num` | `256` | Number of tokens per semantic ID code position |
| `model.code_length` | `4` | Total semantic ID length (including the collision disambiguation token) |
| `model.kl_tau` | `0.1` | Temperature for discrete KL alignment logits |
| `model.kl_logit_mode` | `cos` | Logit normalization mode (`raw`, `zscore`, or `cos`) for discrete KL alignment |
| `model.adapter_layers` | `[256]` | Hidden layer dimensions of the MLP `enc_adapter` / `dec_adapter` projections |
| `model.adapter_activation` | `gelu` | Activation function (`relu`, `gelu`, `silu`, etc.) used in adapter MLPs |
| `model.adapter_dropout` | `0.0` | Dropout rate applied inside adapter MLPs |
| `model.num_beams` | `20` | Beam width used during validation and test generation |
| `trainer.lr_rec` | `0.005` | Learning rate for the generative recommender |
| `trainer.lr_id` | `0.0001` | Learning rate for the RQ-VAE tokenizer during joint optimization |
| `trainer.warm_epoch` | `10` | Number of initial recommender-only warmup epochs before joint optimization |
| `trainer.cycle` | `2` | Alternating update cadence between recommender and tokenizer |
| `trainer.rec_kl_loss` | `0.01` | Recommender-side discrete KL alignment loss weight |
| `trainer.rec_dec_cl_loss` | `0.03` | Recommender-side decoder contrastive alignment loss weight |
| `trainer.id_kl_loss` | `0.0001` | Tokenizer-side discrete KL alignment loss weight |
| `trainer.id_dec_cl_loss` | `0.0003` | Tokenizer-side decoder contrastive alignment loss weight |
| `trainer.finetune_enabled` | `true` | Whether to run post-joint recommender-only finetuning with a frozen tokenizer |
| `trainer.finetune_epochs` | `100` | Maximum epochs for post-joint recommender-only finetuning |
| `trainer.finetune_lr` | `0.0005` | Learning rate for post-joint recommender-only finetuning |
| `trainer.eval_batch_size` | `32` | Beam-search generation batch size at validation and test |

---

## Notes & Pitfalls

- **Fast smoke tests**: `configs/model/etegrec.yaml` uses full-experiment defaults (`max_epochs=200`, `finetune_enabled=true`, `history_max_length=20`, `exclude_history=false`); pass `trainer.max_epochs=1 trainer.finetune_enabled=false` for quick smoke checks.
- **Embedding path resolution**: A bare filename (e.g., `etegrec_hstu_emb_256.npy`) resolves under the dataset parser's `data_dir`; paths containing a directory or absolute paths are used verbatim.
- **Alignment loss scaling**: When using `kl_logit_mode=cos` with small `kl_tau` (e.g., `0.1`), keep `id_kl_loss` and `id_dec_cl_loss` small relative to `id_vq_loss=1.0` so codebook quantization stays stable.
- **Multi-GPU DDP**: Launch Stage 3 with `accelerate launch --multi_gpu` and keep `runtime.device=auto`. Stages 1 and 2 run on a single GPU.
