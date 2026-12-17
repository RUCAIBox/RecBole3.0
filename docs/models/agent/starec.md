# STARec

> **Paper**: [*STARec: An Efficient Agent Framework for Recommender Systems via Autonomous Deliberate Reasoning*](https://arxiv.org/abs/2508.18812) (Wu et al., CIKM 2025)

## Overview

**STARec** is an **agent-based** recommendation framework that maintains evolving per-user textual preference memories through an *initialize → rank → reflect* loop:

1. **Memory initialization**: Summarize each user's initial training interactions (`train_init_interactions`) into a textual profile.
2. **Sequential ranking & reflection**: For subsequent interactions, rank a `recall_budget` candidate list containing the target item (`has_gt=true`) and update the user's memory according to `reflection_mode` (`discrepancy-only`, `always`, or `none`).
3. **Optional teacher-student distillation**: Record train-only teacher rollout traces (`teacher_trace_path`), export LlamaFactory SFT and VeRL GRPO RL datasets via `recbole3.tools.starec_training`, train a student LLM, and evaluate it over a vLLM OpenAI-compatible server.

**Code layout**: [`src/recbole3/model/starec/`](../../../src/recbole3/model/starec/) (`config.py`, `data.py`, `candidates.py`, `feedback.py`, `memory.py`, `prompts.py`, `parser.py`, `reward.py`, `training_data.py`, `model.py`, `trainer.py`, `pipeline.py`), CLI tool [`src/recbole3/tools/starec_training.py`](../../../src/recbole3/tools/starec_training.py), config [`configs/model/starec.yaml`](../../../configs/model/starec.yaml), and full 6-step recipe in [`examples/starec/README.md`](../../../examples/starec/README.md).

---

## Prerequisites

- Install the `starec` extra (`openai>=1.0.0`):
  ```bash
  pip install -e '.[starec]'
  ```
- For API-backed runs (`model.backend=openai`): an OpenAI-compatible endpoint (OpenAI API or local vLLM) and an API key exported under `model.api_key_env` (default `OPENAI_API_KEY`).
- For the full student SFT + RL reproduction recipe in [`examples/starec/`](../../../examples/starec/README.md): **LlamaFactory** (`llamafactory-cli`), **VeRL** (`python -m verl.trainer.main_ppo`), and **vLLM**.

---

## Quick Run

### 1. Deterministic Smoke Test (No API Key Required)

```bash
python -m recbole3.run \
  dataset=amazon2014_retrieval \
  model=starec \
  dataset.category=CDs_and_Vinyl \
  dataset.metadata_mode=fields \
  model.backend=deterministic \
  model.selected_user_count=20 \
  runtime.output_dir=outputs/starec_smoke
```

### 2. Evaluate an OpenAI-Compatible / vLLM Endpoint

```bash
export OPENAI_API_KEY="your-key-or-dummy-for-local-vllm"

python -m recbole3.run \
  dataset=amazon2014_retrieval \
  model=starec \
  dataset.category=CDs_and_Vinyl \
  dataset.metadata_mode=fields \
  model.backend=openai \
  model.api_base_url=http://127.0.0.1:8000/v1 \
  model.api_model_name=/path/to/served/model \
  model.selected_user_count=100 \
  model.async_dispatch=true \
  model.api_batch=8 \
  runtime.output_dir=outputs/starec_api_eval
```

### 3. Full Teacher-Trace → SFT → GRPO RL → vLLM Evaluation Recipe

Follow the 6-script pipeline documented in [`examples/starec/README.md`](../../../examples/starec/README.md) (`prepare_cds_user_split.sh` → `run_cds_teacher_trace.sh` → `export_cds_training_data.sh` → `train_cds_sft_llamafactory.sh` → `train_cds_rl_verl.sh` → `run_cds_vllm_eval.sh`).

---

## Key Configs

Full schema: [`configs/model/starec.yaml`](../../../configs/model/starec.yaml) and [`STARecConfig`](../../../src/recbole3/model/starec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.backend` | `openai` | Backend implementation: `openai` (OpenAI Python SDK) or `deterministic` (offline smoke test) |
| `model.api_base_url` | `https://api.openai.com/v1` | OpenAI SDK base URL (note: `/v1`, **not** `/v1/chat/completions`) |
| `model.api_model_name` | `gpt-4o-mini` | Chat model ID used for ranking and reflection |
| `model.api_key_env` | `OPENAI_API_KEY` | Environment variable holding the API key |
| `model.history_min_length` | `30` | Minimum user history length required for eligibility |
| `model.history_max_length` | `40` | Maximum user history length retained |
| `model.train_init_interactions` | `20` | Number of initial interactions used for memory warmup |
| `model.reflection_mode` | `discrepancy-only` | Memory reflection policy (`discrepancy-only`, `always`, or `none`) |
| `model.selected_user_count` | `1000` | Maximum number of evaluated users (`-1` = all eligible) |
| `model.selected_user_ids_path` | `null` | Optional explicit disjoint user-ID JSONL path from `tools.starec_training split-users` |
| `model.feedback_score_field` | `null` | Raw rating/score column name (e.g., `overall`) used to derive binary feedback |
| `model.feedback_positive_threshold` | `0.0` | Positive feedback threshold (`> threshold` = liked; e.g., `3` for Amazon 5-star ratings) |
| `model.item_text_template` | `null` | Optional format string over `item_table` columns (e.g., `'{title}. Artist/brand: {brand}'`) |
| `model.item_text_field` | `title` | Fallback `item_table` column used as item text when `item_text_template` is unset |
| `model.async_dispatch` | `false` | Whether to dispatch user-sequence API calls concurrently |
| `model.api_batch` | `1` | Concurrency batch size when `async_dispatch=true` |
| `model.memory_load_path` | `null` | Optional path to reload previously serialized user memories |
| `model.memory_save_path` | `starec_memories.jsonl` | Output path for persisting serialized user memories |
| `model.teacher_trace_path` | `null` | When set, writes train-only init/ranking/reflection traces for SFT/RL export |

---

## Notes & Pitfalls

- **MVP constraints**: `STARecConfig` enforces `model.candidate_source=random` and `model.has_gt=true` (setting anything else raises `ValueError`).
- **Base URL format**: Unlike `llmrank` (which takes `/v1/chat/completions`), `starec` uses the OpenAI Python SDK and expects `model.api_base_url` to end in `/v1` (e.g., `http://127.0.0.1:8000/v1`).
- **Reasoning-trace SFT export**: `tools.starec_training export-sft` supports `--sft-reasoning-mode think-tags` (requires teacher responses with `message.reasoning_content`) or `answer-only` (for standard non-reasoning teachers).
- **Rating-based feedback**: On Amazon datasets, pass `dataset.metadata_mode=fields`, `model.feedback_score_field=overall`, and `model.feedback_positive_threshold=3` to preserve rating polarity without modifying dataset labels.
