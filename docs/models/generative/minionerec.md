# MiniOneRec

> **Paper**: [*MiniOneRec: An Open-Source Framework for Scaling Generative Recommendation*](https://arxiv.org/abs/2510.24431) (Kong et al., arXiv 2025)

## Overview

**MiniOneRec** is an end-to-end **generative + LLM-based** recommendation pipeline combining multi-task Semantic ID SFT, recommendation-oriented GRPO reinforcement learning, and trie-constrained beam-search evaluation (`MiniOneRecPipeline`):

- **Stage `sft`**: Extends a causal LLM vocabulary with SID tokens (`add_sid_tokens=true`) and trains on sequential SID prediction plus optional title↔SID alignment (`add_item_alignment_tasks`) and SID-history-to-title fusion (`add_fusion_seqrec_task`).
- **Stage `grpo`**: Post-trains the SFT checkpoint with TRL GRPO using constrained beam rollouts, reference-model KL (`rl_beta`), and `rule` / `ranking` / `ranking_only` rewards (`rl_reward_type`).
- **Stage `evaluation`**: Runs constrained beam-search decoding (`num_beams=50`) with optional seen-item exclusion (`exclude_history`) and reports `recall@k` and `ndcg@k`.

**Code layout**: [`src/recbole3/model/minionerec/`](../../../src/recbole3/model/minionerec/) (`config.py`, `data.py`, `logits.py`, `rewards.py`, `rl.py`, `trainer.py`, `pipeline.py`) and [`configs/model/minionerec.yaml`](../../../configs/model/minionerec.yaml).

---

## Prerequisites

- Install the `minionerec` extra (`bitsandbytes`, `sentence-transformers`, `transformers>=4.40`, `trl>=0.15`):
  ```bash
  pip install -e '.[minionerec]'
  ```
- A pretrained causal LLM (`model.model_name_or_path`, e.g., Qwen2.5-1.5B) — or set `model.train_from_scratch=true`.
- A MiniOneRec-format `item.index.json` (`sid_file`) mapping item IDs to token lists such as `["<a_0>", "<b_1>", ...]`, generated via [`rqvae`](rqvae.md) with `model.sid_output_format=minionerec_index`.

---

## Quick Run

### 1. Stage 1 — SFT (+ Optional Evaluation)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=minionerec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.sid_file=outputs/rqvae_instruments_minionerec/item.index.json \
  model.model_name_or_path=/path/to/Qwen2.5-1.5B \
  model.pipeline_stage=sft \
  runtime.output_dir=outputs/minionerec_sft
```

### 2. Stage 2 — GRPO RL Post-Training

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=minionerec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.sid_file=outputs/rqvae_instruments_minionerec/item.index.json \
  model.model_name_or_path=/path/to/Qwen2.5-1.5B \
  model.model_checkpoint_path=outputs/minionerec_sft/final_checkpoint \
  model.pipeline_stage=grpo \
  runtime.output_dir=outputs/minionerec_grpo
```

### 3. Stage 3 — Offline Constrained Evaluation

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=minionerec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.sid_file=outputs/rqvae_instruments_minionerec/item.index.json \
  model.model_name_or_path=/path/to/Qwen2.5-1.5B \
  model.model_checkpoint_path=outputs/minionerec_grpo/final_checkpoint \
  model.pipeline_stage=evaluation \
  model.exclude_history=false \
  runtime.output_dir=outputs/minionerec_eval
```

---

## Key Configs

Full schema: [`configs/model/minionerec.yaml`](../../../configs/model/minionerec.yaml) and [`MiniOneRecConfig`](../../../src/recbole3/model/minionerec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.sid_file` / `sid_file_item_id_space` | `""` / `recbole` | MiniOneRec SID JSON path and key ID space (`recbole` 0-based or `raw`) |
| `model.model_name_or_path` / `model_checkpoint_path` | `"Qwen/Qwen2.5-1.5B"` / `null` | Base LLM and checkpoint loaded by `grpo` / `evaluation` |
| `model.pipeline_stage` | `sft` | Execution stage: `sft`, `grpo`, or `evaluation` |
| `model.add_item_alignment_tasks` / `add_fusion_seqrec_task` | `true` / `true` | Enable auxiliary title↔SID alignment and SID-to-title SFT tasks |
| `model.train_batch_size` / `num_train_epochs` / `learning_rate` | `16` / `10` / `3e-4` | SFT training hyperparameters (`bf16=true`, `early_stopping_patience=3`) |
| `model.rl_reward_type` / `rl_num_generations` / `rl_beta` | `ranking` / `16` / `1e-3` | GRPO reward (`rule`, `ranking`, `ranking_only`), rollouts per prompt, and KL weight |
| `model.rl_learning_rate` / `rl_num_train_epochs` / `rl_sync_ref_model` | `1e-5` / `2` / `true` | GRPO optimization settings (set `rl_sync_ref_model=false` if TRL/FSDP symbols conflict) |
| `model.num_beams` / `exclude_history` / `topk` | `50` / `false` / `[5, 10, 20]` | Constrained decoding width, history exclusion flag, and reported cutoffs |

---

## Notes & Pitfalls

- **Unique SIDs required**: `require_complete_sid_file=true` and `allow_duplicate_sid_aliases=false` enforce a 1-to-1 item↔SID mapping so decoded SID strings map unambiguously to item IDs.
- **Evaluate GRPO offline**: `evaluate_after_rl` defaults to `false` (inline post-RL eval only runs on rank 0); run a dedicated `model.pipeline_stage=evaluation` pass for full multi-rank Recall@K / NDCG@K.
- **History masking alignment**: Both `exclude_history` and `rl_exclude_history` default to `false` (aligning with both upstream MiniOneRec rollouts and the root [README](../../../README.md) benchmark table); set `model.exclude_history=true` if seen-item filtering is desired.
- **Keep `max_new_tokens` tight**: SIDs are short (typically 3–5 tokens); overly large `max_new_tokens` slows constrained beam search.
