# ReaRec

> **Paper**: [*Think Before Recommend: Unleashing the Latent Reasoning Power for Sequential Recommendation*](https://arxiv.org/abs/2503.22675) (Tang et al., TKDE 2026)

## Overview

**ReaRec** (*Reasoning-enhanced Recommendation*) is a **latent reasoning** sequential recommender that executes $K$ autoregressive "thinking" steps after encoding the user's item history:

- **Step 0**: Encode history `[item_0, ..., item_{L-1}]` with a sequence backbone to obtain initial state $h_0$.
- **Steps $k = 1 \dots K$**: Form reasoning token $r_k = h_{k-1} + \text{RPE}_{k-1}$, append it to the sequence, and re-encode to obtain $h_k$.
- **Two learning strategies**:
  - **ERL** (*Ensemble Reasoning Learning*): Averages $[h_0, \dots, h_K]$ for retrieval scoring and subtracts a KL diversity regularizer ($\mathcal{L} = \mathcal{L}_{\text{CE}} - \lambda_{\text{KL}}\,\text{KL}_{\text{div}}$) to prevent reasoning collapse.
  - **PRL** (*Progressive Reasoning Learning*): Combines final-step CE, progressive-temperature CE ($\tau_k = \tau \cdot \alpha^{K-k}$), and a noise-augmented contrastive trajectory loss ($\mathcal{L} = \mathcal{L}_{\text{CE}}(h_K) + w_{\text{pl}}\mathcal{L}_{\text{prog}} + w_{\text{cl}}\mathcal{L}_{\text{CL}}$).
- **Two sequence backbones**:
  - `sasrec`: Left-padded Transformer with KV caching across reasoning steps ($O(L+k)$ per step).
  - `hstu`: Right-padded HSTU over timestamp-enriched sequences (no KV cache; re-encodes the growing sequence).

**Code layout**: [`src/recbole3/model/rearec/`](../../../src/recbole3/model/rearec/) (`config.py`, `data.py`, `layers.py`, `model.py`, `trainer.py`) and [`configs/model/rearec.yaml`](../../../configs/model/rearec.yaml).

---

## Prerequisites

- `backbone=sasrec` (default): No optional extras required; works on any retrieval dataset.
- `backbone=hstu`: Requires `fbgemm-gpu` (`pip install -e '.[hstu]'`) **and** a dataset with `timestamp` columns (e.g., `amazon2023_retrieval`, `amazon2014_retrieval`).

---

## Quick Run

### 1. SASRec + PRL (Default Strategy)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rearec \
  dataset.category=Musical_Instruments \
  model.backbone=sasrec \
  model.learning_strategy=prl \
  model.reason_step=2 \
  model.warmup_epochs=3 \
  model.noise_factor=0.01 \
  runtime.output_dir=outputs/rearec_sasrec_prl
```

### 2. SASRec + ERL

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rearec \
  dataset.category=Musical_Instruments \
  model.backbone=sasrec \
  model.learning_strategy=erl \
  model.reason_step=2 \
  model.kl_weight=0.05 \
  runtime.output_dir=outputs/rearec_sasrec_erl
```

### 3. HSTU Backbone + PRL

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rearec \
  dataset.category=Musical_Instruments \
  model.backbone=hstu \
  model.learning_strategy=prl \
  model.reason_step=2 \
  model.attention_dim=32 \
  model.linear_hidden_dim=32 \
  runtime.output_dir=outputs/rearec_hstu_prl
```

### 4. Plain SASRec Baseline (Disable Reasoning)

Set `model.reason_step=0` to skip all reasoning steps and evaluate the bare backbone:

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=rearec \
  dataset.category=Musical_Instruments \
  model.backbone=sasrec \
  model.reason_step=0 \
  runtime.output_dir=outputs/rearec_sasrec_baseline
```

---

## Key Configs

Full schema: [`configs/model/rearec.yaml`](../../../configs/model/rearec.yaml) and [`ReaRecConfig`](../../../src/recbole3/model/rearec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.backbone` | `sasrec` | Sequence encoder: `sasrec` or `hstu` |
| `model.learning_strategy` | `prl` | `erl` (ensemble + KL diversity) or `prl` (progressive CE + contrastive noise) |
| `model.reason_step` | `2` | Number of autoregressive reasoning steps $K$ (`0` disables reasoning). Compare `1`, `2`, `3`, and `4` reasoning steps. |
| `model.temperature` | `0.07` | Base softmax temperature for retrieval scoring |
| `model.loss_type` | `auto` | Retrieval loss (`auto` uses full-vocab `ce` for SASRec and `sampled_softmax` for HSTU; can force `ce` or `sampled_softmax`) |
| `model.num_negatives` | `128` | Number of negative samples per step when using `sampled_softmax` |
| `model.normalize_embeddings` | `true` | L2-normalize user/item embeddings before scoring (effective for `backbone=hstu` only) |
| `model.kl_weight` | `0.05` | ERL KL-diversity weight (`0` disables KL) |
| `model.pl_weight` | `1.0` | PRL progressive cross-entropy loss weight |
| `model.temp_scale` | `5.0` | PRL temperature decay base $\alpha$ across reasoning steps. Compare `2.0` and `5.0`. |
| `model.cl_weight` | `1.0` | PRL contrastive loss weight |
| `model.noise_factor` | `0.01` | Standard deviation of Gaussian noise injected in PRL |
| `model.warmup_epochs` | `0` | Number of noise-suppression warmup epochs (`0` = noise always active) |
| `model.dropout` | `0.5` | Sequence encoder backbone dropout rate |
| `model.wrapper_dropout` | `0.2` | Lighter reasoning-wrapper input dropout (kept lower so PRL noise is not drowned out) |
| `model.history_max_length` | `20` | Max sequence length (aligned with README benchmarks) |

---

## Notes & Pitfalls

- **Negative ERL loss is normal**: Because the KL diversity term is subtracted from cross-entropy, total ERL loss frequently goes negative once reasoning steps diverge.
- **Debugging progression**: Validate `backbone=sasrec` with `reason_step=0` first → enable `reason_step=2` + `erl` (`kl_weight=0`, then `>0`) → switch to `prl` (`warmup_epochs=0`) → finally test `backbone=hstu`.
- **HSTU requirements**: `backbone=hstu` raises `RuntimeError` if `fbgemm-gpu` is missing and `ValueError` during dataset preparation if timestamps are absent.
- **`reason_step=0` with PRL**: Automatically skips the contrastive term since there are no reasoning tokens to perturb.
- **Benchmark alignment**: `configs/model/rearec.yaml` defaults to `history_max_length=20`, `trainer.max_epochs=100`, and `trainer.eval.exclude_history=false`, matching the root [README](../../../README.md) benchmark settings.
