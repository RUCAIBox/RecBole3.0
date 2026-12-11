# AgentCF++

> **Paper**: [*AgentCF++: Memory-enhanced LLM-based Agents for Popularity-aware Cross-domain Recommendations*](https://arxiv.org/abs/2502.13843) (Liu et al., SIGIR 2025)

## Overview

**AgentCF++** extends [`agentcf`](agentcf.md) to **cross-domain** agent-based recommendation with hierarchical private/cross-domain memories and optional group shared memory (`AgentCFPPPipeline` + `AgentCFPPTrainer`):

- **Private & cross-domain user memories**: Maintains per-domain private memories (`private[domain]`) alongside deduced cross-domain preference memories (`cross[domain]`), with `use_intermediate_node` controlling whether private single-domain memories are injected at evaluation.
- **Optional group / shared memory (`use_group_memory`)**: Clusters user-tag embeddings via K-Means (`embedding_model`, `embedding_dim`, `group_n_cluster`, `group_num_groups`) to share popularity- and interest-aware group interaction traces (`group_mem_length`) across similar users.
- **Cross-domain evaluation**: Pairs directly with `dataset=agentcfpp_cross` (which auto-downloads Amazon 2023 domains from Hugging Face Hub or reads pre-built CSVs), ranks `candidate_num` per-domain candidates under `prompt_strategy` (`B`, `B+H`, or `B+R`), and reports `ndcg@k`, `recall@k`, and `mrr@k`.

**Code layout**: [`src/recbole3/model/agentcfpp/`](../../../src/recbole3/model/agentcfpp/) (`config.py`, `agents.py`, `group_memory.py`, `data.py`, `llm_client.py`, `prompts.py`, `output_parser.py`, `model.py`, `trainer.py`, `pipeline.py`) and [`configs/model/agentcfpp.yaml`](../../../configs/model/agentcfpp.yaml).

---

## Prerequisites

- Core stdlib HTTP client (`urllib.request` + `asyncio`); no extra needed for API calls.
- Install `.[huggingface]` if letting `dataset=agentcfpp_cross` auto-download Amazon 2023 domains (`dataset.source=amazon2023`).
- An OpenAI-compatible API endpoint for chat completions (and embeddings when `model.use_group_memory=true`), with API key exported under `model.api_key_env`.

---

## Quick Run

### 1. Cross-Domain Run with Auto-Downloaded Amazon 2023 Domains

```bash
export OPENAI_API_KEY="your-api-key"

python -m recbole3.run \
  dataset=agentcfpp_cross \
  model=agentcfpp \
  dataset.source=amazon2023 \
  dataset.max_users=100 \
  model.api_base_url=https://api.openai.com/v1 \
  model.api_model_name=gpt-4o-mini \
  model.api_key_env=OPENAI_API_KEY \
  runtime.output_dir=outputs/agentcfpp_cross
```

### 2. Enable Group Memory + History Prompting (`B+H`)

```bash
python -m recbole3.run \
  dataset=agentcfpp_cross \
  model=agentcfpp \
  model.api_base_url=https://api.openai.com/v1 \
  model.api_model_name=gpt-4o-mini \
  model.api_key_env=OPENAI_API_KEY \
  model.use_group_memory=true \
  model.prompt_strategy=B+H \
  runtime.output_dir=outputs/agentcfpp_group
```

---

## Key Configs

Full schema: [`configs/model/agentcfpp.yaml`](../../../configs/model/agentcfpp.yaml) and [`AgentCFPPConfig`](../../../src/recbole3/model/agentcfpp/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.api_base_url` / `api_model_name` / `api_key_env` | `https://api.openai.com/v1` / `gpt-4o-mini` / `OPENAI_API_KEY` | OpenAI-compatible base URL, chat model ID, and API key env var |
| `model.domain_list` | `[Books, Video_Games, Movies_and_TV]` | Ordered cross-domain list (must align with `dataset.domain_list`) |
| `model.use_intermediate_node` / `prompt_strategy` | `true` / `"B"` | Include private domain memory and select eval prompt (`B`, `B+H`, or `B+R`) |
| `model.candidate_num` / `has_gt` / `match_rule` | `10` / `true` / `fuzzy` | Per-domain candidate count, ground-truth injection, and parser (`fuzzy` or `exact`) |
| `model.use_group_memory` / `embedding_model` / `embedding_dim` | `false` / `text-embedding-3-large` / `128` | Toggle group shared memory and user-tag embedding settings |
| `model.group_n_cluster` / `group_num_groups` / `group_mem_length` | `384` / `10` / `5` | K-Means clustering and shared memory sizing |
| `model.record_path` / `save_agent_state` / `load_agent_state_path` / `group_state_path` | `outputs/agentcfpp_records` / `true` / `""` / `""` | Persistence paths for agent memories and group memory states |

---

## Notes & Pitfalls

- **Keep `domain_list` aligned**: `model.domain_list` and `dataset.domain_list` must contain the same Amazon 2023 domain names (matching keys in `domain_main_category_dict`).
- **API credentials via environment variable**: Export `OPENAI_API_KEY` (or override `model.api_key_env`) before running; override `model.api_base_url` and `model.api_model_name` when using a custom OpenAI-compatible endpoint.
- **Reusing auto-built cross-domain datasets**: Set `dataset.dump_dir=data/agentcfpp_dump` once with `dataset.source=amazon2023` to export local CSVs, then reload quickly via `dataset.source=local_csv` on subsequent experiments.
