# LARES

> **Paper**: [*LARES: Latent Reasoning for Sequential Recommendation*](https://arxiv.org/abs/2505.16865) (Liu et al., arXiv 2025)

## Overview

**LARES** (*Latent Reasoning for Sequential Recommendation*) is a **latent reasoning** sequential recommender that scales test-time compute via recurrent transformer depth and two-stage SL → RL optimization (`LARESTrainer`):

- **Recurrent-depth architecture**: Splits the sequence encoder into a `pre_encoder` (`n_pre_layers`) and a weight-tied recurrent `core_encoder` (`n_core_layers`) that iteratively refines a latent state fused via `adapter_type` (`add`, `concat`, or `linear`).
- **Stage `SL` (Supervised Learning)**: Randomly samples the recurrence step count during training (`sampling_scheme`, e.g., `poisson-lognormal` around `mean_recurrence`) and optimizes next-item cross-entropy together with inter-sequence (`alpha`) and intra-sequence step-wise (`gamma`) contrastive regularizers.
- **Stage `RL` (GRPO Post-Training)**: Loads a pretrained SL checkpoint (`pretrain_model_path`) and optimizes recurrent reasoning trajectories with GRPO (`group_num`, KL weight `beta`, `reward_metric`: `recall` or `ndcg` at `k`).
- **Recurrence-scaling evaluation**: Evaluates multiple test-time recurrence budgets via `test_recurrence_ratios` (e.g., `[0.25, 0.5, 1, 2]` × `mean_recurrence`).

**Code layout**: [`src/recbole3/model/lares/`](../../../src/recbole3/model/lares/) (`config.py`, `data.py`, `model.py`, `trainer.py`) and [`configs/model/lares.yaml`](../../../configs/model/lares.yaml).

---

## Prerequisites

- No optional extras required (pure PyTorch + core RecBole3.0 dependencies).
- Works on any retrieval dataset (timestamps and item metadata are not required).

---

## Quick Run

### 1. Stage 1 — Supervised Learning (`stage=SL`)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lares \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.stage=SL \
  runtime.output_dir=outputs/lares_instruments_sl
```

### 2. Stage 2 — GRPO RL Post-Training (`stage=RL`)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lares \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.stage=RL \
  model.pretrain_model_path=outputs/lares_instruments_sl/checkpoints/best_model.pt \
  model.reward_metric=recall \
  model.group_num=4 \
  model.beta=1.0 \
  trainer.optimizer.kwargs.lr=1e-4 \
  runtime.output_dir=outputs/lares_instruments_rl
```

---

## Key Configs

Full schema: [`configs/model/lares.yaml`](../../../configs/model/lares.yaml) and [`LARESConfig`](../../../src/recbole3/model/lares/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.stage` | `SL` | Training stage: `SL` (supervised) or `RL` (GRPO reinforcement learning) |
| `model.n_pre_layers` | `2` | Number of pre-encoder transformer layers |
| `model.n_core_layers` | `2` | Number of recurrent core transformer layers |
| `model.hidden_size` | `64` | Hidden representation width |
| `model.n_heads` | `2` | Number of attention heads per layer |
| `model.mean_recurrence` | `3` | Mean number of training recurrence steps |
| `model.sampling_scheme` | `poisson-lognormal` | Training recurrence step sampler (`poisson-lognormal`, `uniform`, `constant`, `non-recurrent`, etc.) |
| `model.state_init_method` | `normal` | Initial latent state initialization scheme (`zero`, `normal`, or `normal_zero`) |
| `model.adapter_type` | `add` | Fusion adapter between input and recurrent state (`add`, `concat`, or `linear`) |
| `model.test_recurrence_ratios` | `[0.25, 0.5, 1, 2]` | Multipliers of `mean_recurrence` evaluated at test time |
| `model.tau` | `1.0` | Contrastive temperature |
| `model.alpha` | `0.2` | Inter-sequence contrastive loss weight |
| `model.gamma` | `0.1` | Intra-sequence contrastive loss weight |
| `model.sem_func` | `dot` | Similarity function (`dot` or `cos`) |
| `model.pretrain_model_path` | `null` | SL checkpoint path required when `model.stage=RL` |
| `model.k` | `10` | Top-K cutoff used for GRPO reward computation |
| `model.beta` | `1.0` | GRPO KL divergence penalty weight |
| `model.group_num` | `4` | Number of sampled rollouts per group in GRPO |
| `model.reward_metric` | `recall` | GRPO reward metric (`recall` or `ndcg`) |

---

## Notes & Pitfalls

- **Two-stage workflow**: Always run `model.stage=SL` first to produce `checkpoints/best_model.pt`, then pass that path to `model.pretrain_model_path` with `model.stage=RL` (typically with a smaller learning rate than SL).
- **Non-recurrent ablation**: Set `model.sampling_scheme=non-recurrent` to benchmark the bare transformer backbone without recurrent latent steps.
- **Internal item ID offset**: LARES shifts 0-based framework item IDs by `ITEM_ID_OFFSET=1` internally (`0` = padding); `configs/model/lares.yaml` is already aligned to the root [README](../../../README.md) benchmark defaults (`history_max_length=20`, `exclude_history=false`).
