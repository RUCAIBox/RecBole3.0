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
| `model.sid_file` | `""` | Path to MiniOneRec SID JSON file |
| `model.sid_file_item_id_space` | `recbole` | Key ID space of `sid_file` (`recbole` 0-based or `raw`) |
| `model.model_name_or_path` | `"Qwen/Qwen2.5-1.5B"` | Base causal LLM path or HF Hub ID |
| `model.model_checkpoint_path` | `null` | Checkpoint loaded when `pipeline_stage` is `grpo` or `evaluation` |
| `model.pipeline_stage` | `sft` | Execution stage: `sft`, `grpo`, or `evaluation` |
| `model.add_item_alignment_tasks` | `true` | Whether to include auxiliary title-to-SID and SID-to-title alignment tasks in SFT |
| `model.add_fusion_seqrec_task` | `true` | Whether to include the auxiliary SID-to-title fusion sequential recommendation task in SFT |
| `model.train_batch_size` | `16` | SFT training batch size (`bf16=true`, `early_stopping_patience=3`) |
| `model.num_train_epochs` | `10` | Number of SFT training epochs |
| `model.learning_rate` | `3e-4` | SFT learning rate |
| `model.rl_reward_type` | `ranking` | GRPO reward formulation (`rule`, `ranking`, or `ranking_only`) |
| `model.rl_num_generations` | `16` | Number of sampled GRPO rollouts per prompt |
| `model.rl_beta` | `1e-3` | GRPO KL divergence penalty weight |
| `model.rl_learning_rate` | `1e-5` | GRPO learning rate |
| `model.rl_num_train_epochs` | `2` | Number of GRPO training epochs |
| `model.rl_sync_ref_model` | `true` | Whether to periodically synchronize the GRPO reference model (set `false` if TRL/FSDP symbols conflict) |
| `model.num_beams` | `50` | Constrained decoding beam width |
| `model.exclude_history` | `false` | Whether to mask seen history items during evaluation |
| `model.topk` | `[5, 10, 20]` | Reported Top-K ranking cutoffs |

---

## Notes & Pitfalls

- **Unique SIDs required**: `require_complete_sid_file=true` and `allow_duplicate_sid_aliases=false` enforce a 1-to-1 item↔SID mapping so decoded SID strings map unambiguously to item IDs.
- **Evaluate GRPO offline**: `evaluate_after_rl` defaults to `false` (inline post-RL eval only runs on rank 0); run a dedicated `model.pipeline_stage=evaluation` pass for full multi-rank Recall@K / NDCG@K.
- **History masking alignment**: Both `exclude_history` and `rl_exclude_history` default to `false` (aligning with both upstream MiniOneRec rollouts and the root [README](../../../README.md) benchmark table); set `model.exclude_history=true` if seen-item filtering is desired.
- **Keep `max_new_tokens` tight**: SIDs are short (typically 3–5 tokens); overly large `max_new_tokens` slows constrained beam search.
