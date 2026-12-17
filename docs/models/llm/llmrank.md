# LLMRank

> **Paper**: [*Large Language Models are Zero-Shot Rankers for Recommender Systems*](https://arxiv.org/abs/2305.08845) (Hou et al., ECIR 2024)

## Overview

**LLMRank** (*Large Language Models are Zero-Shot Rankers for Recommender Systems*) is an **inference-only LLM-based** listwise reranker:

1. Build per-user candidate lists for `valid` and `test` via the shared candidate generator ([`src/recbole3/dataset/candidates.py`](../../../src/recbole3/dataset/candidates.py)): `random`, `bm25`, or any registered retrieval backbone (e.g., `hstu`).
2. Inject `candidate_item_ids` into evaluation frames (`LLMRankPipeline`).
3. Format user history + candidates with a prompt strategy (`sequential`, `recency_focused`, or `in_context_learning`), query an OpenAI-compatible LLM (or `identity` / `heuristic_overlap` baseline), parse responses (`title` or `index`), and compute retrieval metrics (`ndcg@k`, `recall@k`).

`LLMRankTrainer` does **not** train a reranker; any neural backbone auto-training happens during candidate construction inside `dataset/candidates.py`.

**Code layout**: [`src/recbole3/model/llmrank/`](../../../src/recbole3/model/llmrank/) (`config.py`, `data.py`, `model.py`, `trainer.py`, `pipeline.py`, plus backward-compatible re-export `candidates.py`), shared [`src/recbole3/dataset/candidates.py`](../../../src/recbole3/dataset/candidates.py), and [`configs/model/llmrank.yaml`](../../../configs/model/llmrank.yaml).

---

## Prerequisites

- Install the `llmrank` extra (`nltk`, `tqdm`, `transformers`, `jinja2`, `openai`):
  ```bash
  pip install -e '.[llmrank]'
  ```
- For `candidate_source=bm25`, ensure NLTK tokenizers/stopwords are available:
  ```bash
  python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
  ```
- For `candidate_source=hstu`, also install `.[hstu]`.
- For `backend=openai`, provide an OpenAI-compatible chat-completions server (e.g., vLLM / SGLang or hosted API) and export the key variable configured by `model.api_key_env` (default `OPENAI_API_KEY`).

---

## Quick Run

### 1. Backbone Baseline (`hstu` + `identity`, No LLM Calls)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llmrank \
  dataset.category=Video_Games \
  model.candidate_source=hstu \
  model.backend=identity \
  runtime.output_dir=outputs/llmrank_hstu_identity
```

### 2. Zero-Shot Reranking (`random` Candidates + Local vLLM)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llmrank \
  dataset.category=Video_Games \
  model.candidate_source=random \
  model.backbone_topk=20 \
  model.recall_budget=20 \
  model.has_gt=true \
  model.shuffle=true \
  model.backend=openai \
  model.api_base_url=http://127.0.0.1:8000/v1/chat/completions \
  model.api_model_name=/path/to/served/model \
  runtime.output_dir=outputs/llmrank_random_vllm
```

### 3. HSTU Backbone (Auto-Trained or Pretrained) + LLM Reranking

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llmrank \
  dataset.category=Video_Games \
  model.candidate_source=hstu \
  model.backbone_checkpoint_path=outputs/my_hstu/checkpoints/best_model.pt \
  model.backend=openai \
  model.selected_user_count=1000 \
  model.api_base_url=http://127.0.0.1:8000/v1/chat/completions \
  model.api_model_name=/path/to/served/model \
  runtime.output_dir=outputs/llmrank_hstu_vllm
```

---

## Key Configs

Full schema: [`configs/model/llmrank.yaml`](../../../configs/model/llmrank.yaml) and [`LLMRankConfig`](../../../src/recbole3/model/llmrank/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.candidate_source` | `bm25` | `random`, `bm25`, or any registered retrieval model (e.g., `hstu`) |
| `model.backbone_topk` | `100` | Number of raw candidates retrieved by the first-stage backbone |
| `model.recall_budget` | `20` | Final candidate count passed to the LLM reranker |
| `model.selected_user_count` | `200` | Number of evaluated users (`-1` = all evaluable users) |
| `model.has_gt` | `false` | Whether to force-insert the ground-truth item into the candidate list |
| `model.fix_pos` | `-1` | Fixed insertion position when `has_gt=true` (`-1` places ground truth at the end) |
| `model.shuffle` | `false` | Whether to randomly shuffle candidate order before prompting |
| `model.backbone_checkpoint_path` | `null` | Existing backbone checkpoint; if `null`, auto-trains using `model.backbone_model` & `model.backbone_trainer` |
| `model.candidate_cache_dir` | `outputs/candidate_cache` | Directory for caching retrieved candidates and auto-trained backbones |
| `model.refresh_candidate_cache` | `false` | Whether to bypass and regenerate cached first-stage candidates |
| `model.prompt_strategy` | `sequential` | Prompt template (`sequential`, `recency_focused`, or `in_context_learning`) |
| `model.parsing_strategy` | `title` | Response parsing strategy (`title` or `index`) |
| `model.domain` | `product` | Prompt domain wording (`product`, `movie`, or `item`) |
| `model.boots` | `0` | Number of position-bias bootstrapping rerank rounds (`0` disables bootstrapping) |
| `model.backend` | `openai` | `identity` (no rerank), `heuristic_overlap`, or `openai` (OpenAI-compatible chat completions) |
| `model.api_base_url` | `https://api.openai.com/v1/chat/completions` | Chat-completions endpoint URL |
| `model.api_model_name` | `gpt-4o-mini` | Chat model name sent to the API endpoint |
| `model.api_key_env` | `OPENAI_API_KEY` | Environment variable holding the API key |
| `model.async_dispatch` | `true` | Whether to dispatch API requests concurrently |
| `model.api_batch` | `8` | Concurrency batch size when `async_dispatch=true` |
| `model.api_response_cache_path` | `outputs/candidate_cache/llmrank_api_responses.jsonl` | On-disk JSONL cache for prompt-response reuse |

---

## Notes & Pitfalls

- **Recommended debugging sequence**: Always run `backend=identity` first to verify backbone retrieval quality and candidate-cache alignment before switching to `backend=openai` and comparing prompt/parsing strategies.
- **No reranker training history**: `trainer.max_epochs=0` by design — `LLMRankTrainer.run()` only evaluates `valid` and `test`. Backbone auto-training is governed by `model.backbone_trainer` (supports both `stopping_step` and `early_stopping.*`, loading `best_model.pt` by default).
- **Candidate difficulty controls**: Double-check `has_gt`, `fix_pos`, and `shuffle` — for zero-shot reranking with `random` candidates, set `has_gt=true` and `shuffle=true`; for realistic end-to-end retrieval + reranking with `hstu`/`bm25`, keep `has_gt=false`.
- **Custom retrieval backbones**: Any registered `BaseRetrievalModel` supporting `predict(..., k=..., candidate_item_ids=None, exclude_item_ids=..., exclude_mask=...)` can be plugged into `model.candidate_source`.
- **Dataset metadata override**: `configs/model/llmrank.yaml` sets `dataset.metadata_mode=fields` so item `title` fields are available while respecting the dataset's default `download_source`.
