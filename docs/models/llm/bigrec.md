# BIGRec

> **Paper**: [*A Bi-Step Grounding Paradigm for Large Language Models in Recommendation Systems*](https://arxiv.org/abs/2308.08434) (Bao et al., ACM TORS 2025)

## Overview

**BIGRec** (*Bi-Step Grounding Paradigm for Large Language Models in Recommendation*, Bao et al., arXiv:2308.08434) is an **LLM-based** generative grounding recommender:

1. **Step 1 — Language → Recommendation space**: Fine-tune a causal LLM with LoRA on Alpaca-style history-to-title prompts (`BIGRecTrainer.fit()` via Hugging Face `Trainer`).
2. **Step 2 — Recommendation → Actual item space**: Generate oracle titles via beam search, extract last-token LLM embeddings for both oracle titles and catalog items, and rank items by L2 distance (optionally reweighted via popularity or CF signals, Eq. 3).

Evaluation runs in three sequential phases (**Generation → Embedding → Ranking**) so each heavy model is freed from VRAM before the next loads. Generation runs in a one-shot offline **vLLM** subprocess (`LLM.beam_search()`), since vLLM ≥ 0.6.4 removed `use_beam_search` from the HTTP completions API.

**Code layout**: [`src/recbole3/model/bigrec/`](../../../src/recbole3/model/bigrec/) (`config.py`, `data.py`, `generator.py`, `vllm_offline.py`, `grounding.py`, `trainer.py`, `pipeline.py`) and [`configs/model/bigrec.yaml`](../../../configs/model/bigrec.yaml).

---

## Prerequisites

- Install the `bigrec` extra (`transformers>=4.40,<6.0`, `peft>=0.9.0,<0.19.0`, `tqdm`):
  ```bash
  pip install -e '.[bigrec]'
  ```
- Install **vLLM** (`vllm>=0.6.4`) in the current environment or a dedicated conda environment (pointed to via `model.vllm_conda_env`).
- Optional: `bitsandbytes` for `load_in_8bit=true`; `flash-attn` for `attn_implementation=flash_attention_2`.
- Local path or Hugging Face Hub ID for a pretrained causal LLM (`model.llm_path`).
- Dataset with item titles (default `configs/model/bigrec.yaml` overrides `dataset.metadata_mode=fields`).

---

## Quick Run

### 1. LoRA SFT + Evaluation (Default)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=bigrec \
  dataset.category=Musical_Instruments \
  model.llm_path=/path/to/Llama-3.1-8B-Instruct \
  model.device_id=0 \
  model.vllm_device_id=0 \
  model.vllm_tensor_parallel_size=1 \
  model.vllm_conda_env="" \
  runtime.output_dir=outputs/bigrec_instruments
```

### 2. Evaluation Only from a Saved LoRA Checkpoint

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=bigrec \
  dataset.category=Musical_Instruments \
  model.llm_path=/path/to/Llama-3.1-8B-Instruct \
  model.pipeline_stage=evaluation \
  model.checkpoint_path=outputs/bigrec_instruments/checkpoint \
  model.device_id=0 \
  model.vllm_device_id=0 \
  model.vllm_tensor_parallel_size=1 \
  runtime.output_dir=outputs/bigrec_instruments_eval
```

### 3. Popularity / CF Grounding with Automatic Validation γ Search (Eq. 3)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=bigrec \
  dataset.category=Musical_Instruments \
  model.llm_path=/path/to/Llama-3.1-8B-Instruct \
  model.grounding_mode=popularity \
  model.grounding_gamma_search=true \
  runtime.output_dir=outputs/bigrec_instruments_pop_search
```

For CF weighting, pass `model.grounding_mode=cf` (or `popularity+cf`) together with `model.cf_score_path=/path/to/scores.pt` (1-D float tensor of length `num_items`).

---

## Key Configs

Full schema: [`configs/model/bigrec.yaml`](../../../configs/model/bigrec.yaml) and [`BIGRecConfig`](../../../src/recbole3/model/bigrec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.llm_path` | `"meta-llama/Llama-3.1-8B-Instruct"` | Local path or HF Hub ID of the base CausalLM |
| `model.device_id` | `0` | Training/embedding GPU index (ignored under `torchrun`) |
| `model.pipeline_parallel` | `false` | Enable pipeline parallelism to shard the LLM across `pipeline_parallel_gpus` |
| `model.torch_dtype` | `float16` | Model weight dtype (`float16` or `bfloat16`) |
| `model.attn_implementation` | `sdpa` | Attention backend (`sdpa`, `eager`, or `flash_attention_2`) |
| `model.use_lora` | `true` | Whether to enable LoRA adapters (`lora_target_modules: [q_proj, v_proj]`) |
| `model.lora_r` | `8` | LoRA rank |
| `model.lora_alpha` | `16` | LoRA scaling factor |
| `model.train_on_inputs` | `true` | `true` computes full-sequence SFT loss (official default); `false` masks prompt tokens with `-100` |
| `model.sample_num` | `-1` | Random training subsample size (`-1` = full split) |
| `model.max_steps` | `-1` | Optional hard training step cap (`-1` = train for full epochs) |
| `model.history_max_length` | `20` | Maximum recent history items included in the prompt |
| `model.domain` | `product` | Prompt domain wording (`product`, `movie`, or `item`) |
| `model.embedding_use_base_model` | `true` | Extract item & oracle embeddings with the base LLM (no LoRA) so both share one vector space |
| `model.embedding_cache_dir` | `outputs/bigrec/embeddings` | Disk cache directory (`<dataset>_<split>_item_embs.pt`) for catalog embeddings |
| `model.refresh_embedding_cache` | `false` | Whether to recompute and overwrite cached catalog embeddings |
| `model.grounding_mode` | `none` | Eq. 3 grounding reweighting mode (`none`, `popularity`, `cf`, or `popularity+cf`) |
| `model.grounding_gamma` | `1.0` | Grounding reweighting strength $\gamma$ |
| `model.grounding_gamma_search` | `false` | Whether to run the 199-value validation grid search for `grounding_gamma` |
| `model.eval_protocol` | `full` | Evaluation protocol (`full` or `sampled`) |
| `model.exclude_history` | `false` | Whether to mask seen history items during evaluation |
| `model.eval_user_num` | `5000` | Maximum number of evaluated users (`-1` = all users) |
| `model.vllm_conda_env` | `""` | Optional conda environment name for running offline vLLM beam search (`num_beams: 4`) |
| `model.vllm_device_id` | `0` | GPU index assigned to the offline vLLM subprocess |
| `model.vllm_tensor_parallel_size` | `1` | Tensor parallel size for offline vLLM generation |
| `model.vllm_gpu_memory_utilization` | `0.85` | Fraction of GPU memory allocated to the vLLM engine |
| `model.pipeline_stage` | `training` | Execution stage: `training` (fit + eval) or `evaluation` (eval saved checkpoint) |
| `model.checkpoint_path` | `null` | Saved checkpoint path loaded when `pipeline_stage=evaluation` |

---

## Notes & Pitfalls

- **Left-padding everywhere**: Unlike typical right-padded SFT setups, `BIGRecTrainer` uses `padding_side="left"` for both SFT training (matching official BIGRec) and embedding extraction (so position `-1` is always the final real token).
- **Point to local weights if offline**: `configs/model/bigrec.yaml` defaults to `meta-llama/Llama-3.1-8B-Instruct` on GPU `0` (`vllm_conda_env=""`); override `model.llm_path` and `model.vllm_conda_env` if using a local checkpoint or a dedicated vLLM conda environment.
- **Stale embedding cache**: The cache filename encodes dataset and split, **not** `llm_path` or LoRA checkpoint. Set `model.refresh_embedding_cache=true` or use a separate `model.embedding_cache_dir` whenever switching backbones.
- **Eq. 3 rank-1 invariance**: Per-row min-max normalization maps the closest L2 item to $\hat{D}=0$, so $\tilde{D} = \hat{D}(1+W)^{-\gamma} = 0$ stays rank 1; grounding weights primarily reorder ranks 2..K.
- **VRAM management**: Enable `model.gradient_checkpointing=true` (default), lower `train_batch_size`, or set `load_in_8bit=true` during SFT; lower `vllm_gpu_memory_utilization` if vLLM fails with free-memory errors.
- **Debugging order**: Smoke-test with `model.max_steps=5 model.eval_user_num=32 model.grounding_mode=none`, inspect generated titles in `vllm_gen_io`, verify base L2 metrics, and only then enable `grounding_mode` + `grounding_gamma_search=true`.
