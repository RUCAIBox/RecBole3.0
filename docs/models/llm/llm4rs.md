# LLM4RS

> **Paper**: [*Uncovering ChatGPT's Capabilities in Recommender Systems*](https://arxiv.org/abs/2305.02182) (Dai et al., RecSys 2023)

## Overview

**LLM4RS** is an **evaluation-only LLM-based** recommendation probe that benchmarks prompt-based LLMs across three canonical ranking policies (`LLM4RSPipeline` + `LLM4RSTrainer`):

- **Three ranking policies (`ranking_policy`)**:
  - `point`: Point-wise rating/preference judgment per candidate.
  - `pair`: Pair-wise comparisons across candidate pairs.
  - `list`: List-wise ordering of `candidate_num` candidates (labeled with letters `A`, `B`, ...; up to 26).
- **Few-shot & domain prompting**: Reserves leading rows (`example_pool_size=5`, `begin_index=5`) to sample `example_num` in-context demonstrations, with domain wording (`Movie`, `Music`, `Book`, `News`, or `agnostic`).
- **Shared candidate generation & tie-aware metrics**: Delegates candidate construction to [`src/recbole3/dataset/candidates.py`](../../../src/recbole3/dataset/candidates.py) (`random`, `prepared`, `bm25`, or any retrieval backbone) and evaluates `ndcg@k`, `recall@k`, `mrr@k`, `precision@k`, and `map@k` while retaining ties faithfully.

**Code layout**: [`src/recbole3/model/llm4rs/`](../../../src/recbole3/model/llm4rs/) (`config.py`, `data.py`, `model.py`, `trainer.py`, `pipeline.py`), shared [`src/recbole3/dataset/candidates.py`](../../../src/recbole3/dataset/candidates.py), and [`configs/model/llm4rs.yaml`](../../../configs/model/llm4rs.yaml).

---

## Prerequisites

- No extra required for the `identity` smoke backend; for `backend=openai`, provide an OpenAI-compatible chat-completions endpoint (hosted API or local vLLM/SGLang) and export the key in `model.api_key_env` (default `OPENAI_API_KEY`).
- For `candidate_source=bm25`, install `nltk` (`punkt`, `stopwords`); for `candidate_source=hstu`, install `.[hstu]`.
- Dataset with item titles (`dataset.metadata_mode=fields`).

---

## Quick Run

### 1. Offline Smoke Check (`backend=identity`)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llm4rs \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.backend=identity \
  model.selected_user_count=50 \
  runtime.output_dir=outputs/llm4rs_smoke
```

### 2. List-Wise Prompting Against an OpenAI-Compatible / vLLM Server

```bash
export OPENAI_API_KEY="your-key-or-dummy"

python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llm4rs \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.ranking_policy=list \
  model.candidate_num=5 \
  model.example_num=1 \
  model.backend=openai \
  model.api_base_url=http://127.0.0.1:8001/v1/chat/completions \
  model.api_model_name=Qwen2.5-7B-Instruct \
  model.async_dispatch=true \
  model.api_batch=8 \
  runtime.output_dir=outputs/llm4rs_list
```

### 3. Pair-Wise or Point-Wise Evaluation

Switch policy via `model.ranking_policy=pair` or `model.ranking_policy=point` (keeping `model.candidate_num=5` and `model.temperature=0.0`).

---

## Key Configs

Full schema: [`configs/model/llm4rs.yaml`](../../../configs/model/llm4rs.yaml) and [`LLM4RSConfig`](../../../src/recbole3/model/llm4rs/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.ranking_policy` | `list` | Ranking paradigm: `point`, `pair`, or `list` |
| `model.domain` | `agnostic` | Domain wording (`Movie`, `Music`, `Book`, `News`, or `agnostic`) |
| `model.no_instruction` | `false` | Whether to omit the task instruction header from prompts |
| `model.history_max_length` | `5` | Number of recent history items shown in the prompt |
| `model.candidate_num` | `5` | Number of candidates evaluated per request (max 26 for letter choices) |
| `model.example_num` | `1` | Number of few-shot demonstrations included per prompt |
| `model.example_pool_size` | `5` | Number of leading interactions reserved as the few-shot demonstration pool |
| `model.begin_index` | `5` | Start index of evaluated rows after the example pool (`end_index` caps eval rows) |
| `model.candidate_source` | `random` | Candidate generator (`random`, `prepared`, `bm25`, or any registered retrieval backbone) |
| `model.selected_user_count` | `-1` | Maximum number of evaluated users (`-1` = all users) |
| `model.backend` | `openai` | Execution backend: `identity` (offline) or `openai` (OpenAI-compatible chat completions) |
| `model.api_base_url` | `https://api.openai.com/v1/chat/completions` | Chat-completions endpoint URL |
| `model.api_model_name` | `gpt-4o-mini` | Chat model name sent to the API endpoint |
| `model.temperature` | `0.0` | Sampling temperature for API completions |
| `model.max_output_tokens` | `10` | Maximum tokens generated per API completion |
| `model.async_dispatch` | `false` | Whether to dispatch API requests concurrently |
| `model.api_batch` | `1` | Concurrency batch size when `async_dispatch=true` |
| `model.api_response_cache_path` | `outputs/candidate_cache/llm4rs_api_responses.jsonl` | Disk JSONL cache reusing identical prompt responses |

---

## Notes & Pitfalls

- **API cost of `pair` and `point` policies**: `list` makes 1 LLM call per user, `point` makes `candidate_num` calls per user, and `pair` makes $\binom{\text{candidate\_num}}{2}$ calls per user; test with `model.end_index=25` or `model.selected_user_count=50` before launching full splits.
- **Full chat-completions URL**: `model.api_base_url` expects the full chat-completions endpoint (`.../v1/chat/completions`).
- **Evaluation-only**: `trainer.max_epochs=0` by design; `LLM4RSTrainer` directly evaluates prompts and computes `ndcg`, `recall`, `mrr`, `precision`, and `map` at `ks=[1, 3, 5]`.
