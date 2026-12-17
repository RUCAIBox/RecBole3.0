# AgentCF

> **Paper**: [*AgentCF: Collaborative Learning with Autonomous Language Agents for Recommender Systems*](https://arxiv.org/abs/2310.09233) (Zhang et al., WWW 2024)

## Overview

**AgentCF** is an **agent-based** recommender that models **both users and items as autonomous LLM agents** with natural-language memories optimized via collaborative reflection (`AgentCFPipeline` + `AgentCFTrainer`):

- **Dual-agent optimization (collaborative learning)**: During training rounds (`all_update_rounds`), each user agent interacts with positive and negative item agents; when predictions disagree with real interactions, both user and item agents reflect and update their textual preference/characteristic memories (`update_neg_item` optionally updates negative item memories too).
- **Flexible evaluation modes**: Ranks candidate sets (`recall_budget=20`, `has_gt=true`) using `evaluation_mode` (`basic`, `sequential`, or `rag`) and `item_representation` (`direct` or `rag`), parsing ranked titles via `fuzzy` or `exact` matching.
- **State persistence**: Saves trained user/item agent memories (`save_agent_state=true`) under `record_path` and supports reloading via `load_agent_state_path` for evaluation-only runs.

**Code layout**: [`src/recbole3/model/agentcf/`](../../../src/recbole3/model/agentcf/) (`config.py`, `agents.py`, `data.py`, `llm_client.py`, `prompts.py`, `output_parser.py`, `model.py`, `trainer.py`, `pipeline.py`) and [`configs/model/agentcf.yaml`](../../../configs/model/agentcf.yaml).

---

## Prerequisites

- No extra Python packages required (`llm_client.py` uses Python stdlib `urllib.request` + `asyncio`).
- An OpenAI-compatible API endpoint serving chat completions (and embeddings when using `rag` mode/representation), with API key exported under `model.api_key_env` (e.g., `OPENAI_API_KEY`).
- AgentCF dataset (`dataset=agentcf` with local `data_dir`, `dataset_name`, `item_file`) or a compatible retrieval dataset with item titles (`amazon2023_retrieval`, `dataset.metadata_mode=fields`).

---

## Quick Run

### 1. Train & Evaluate AgentCF on Local AgentCF Dataset

```bash
export OPENAI_API_KEY="your-api-key"

python -m recbole3.run \
  dataset=agentcf \
  model=agentcf \
  dataset.data_dir=/path/to/agentcf/dataset \
  dataset.dataset_name=CDs-100-user-dense \
  dataset.item_file=CDs.item \
  model.api_base_url=https://api.openai.com/v1 \
  model.api_model_name=gpt-3.5-turbo \
  model.api_key_env=OPENAI_API_KEY \
  runtime.output_dir=outputs/agentcf_cds
```

### 2. Evaluate from Saved Agent States

```bash
python -m recbole3.run \
  dataset=agentcf \
  model=agentcf \
  dataset.data_dir=/path/to/agentcf/dataset \
  model.api_base_url=https://api.openai.com/v1 \
  model.api_model_name=gpt-3.5-turbo \
  model.api_key_env=OPENAI_API_KEY \
  model.load_agent_state_path=outputs/agentcf_records/agent_states.json \
  trainer.max_epochs=0 \
  runtime.output_dir=outputs/agentcf_cds_eval
```

---

## Key Configs

Full schema: [`configs/model/agentcf.yaml`](../../../configs/model/agentcf.yaml) and [`AgentCFConfig`](../../../src/recbole3/model/agentcf/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.api_base_url` | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `model.api_model_name` | `gpt-4o-mini` | Chat model name used for agent simulation and ranking |
| `model.api_key_env` | `OPENAI_API_KEY` | Environment variable holding the API key |
| `model.embedding_model` | `text-embedding-ada-002` | Embedding model name (used when `item_representation=rag` or `evaluation_mode=rag`) |
| `model.api_batch` | `20` | Async batch size for embedding API requests |
| `model.chat_api_batch` | `10` | Async batch size for chat completion API requests |
| `model.all_update_rounds` | `2` | Number of collaborative reflection rounds per batch |
| `model.update_neg_item` | `false` | Whether to update memory for negative items during reflection |
| `model.evaluation_mode` | `basic` | Evaluation style (`basic`, `sequential`, or `rag`) |
| `model.item_representation` | `direct` | Item representation mode (`direct` or `rag`) |
| `model.recall_budget` | `20` | Number of candidates in the evaluation pool |
| `model.has_gt` | `true` | Whether to guarantee ground-truth inclusion in the candidate pool |
| `model.match_rule` | `fuzzy` | Response matching parser (`fuzzy` or `exact`) |
| `model.domain` | `cd` | Prompt domain wording (`cd` or `movie`) |
| `model.record_path` | `outputs/agentcf_records` | Directory for saving interaction records and agent state |
| `model.save_agent_state` | `true` | Whether to persist learned agent memory checkpoints |
| `model.load_agent_state_path` | `""` | Path to a saved agent-memory checkpoint to resume from |

---

## Notes & Pitfalls

- **API credentials via environment variable**: Export `OPENAI_API_KEY` (or override `model.api_key_env`) before running; override `model.api_base_url` and `model.api_model_name` when targeting a local vLLM / OpenAI-compatible server.
- **API latency & rate limits**: Tune `model.chat_api_batch`, `model.request_retries`, and `model.retry_backoff_sec` to match your endpoint's throughput limits.
- **Candidate files on `dataset=agentcf`**: `candidate_file_suffix` (default `random`) must match the pre-generated candidate suffix in `dataset.data_dir`.
