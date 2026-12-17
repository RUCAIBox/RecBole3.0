# E4SRec

> **Paper**: [*E4SRec: An Elegant Effective Efficient Extensible Solution of Large Language Models for Sequential Recommendation*](https://arxiv.org/abs/2312.02443) (Li et al., arXiv 2023)

## Overview

**E4SRec** is an **LLM-based** sequential recommender that injects item ID embeddings directly into a causal LLM and scores the entire item catalog in a **single forward pass**:

- **ID-to-LLM projection**: Loads pretrained collaborative item embeddings (`item_embed_path`, `.pkl` of shape `[num_items, item_embed_dim]`) — or initializes learnable item embeddings if unset — and projects them into the LLM input embedding space between prompt prefix/suffix tokens (`prompt_template`, `response_split`).
- **LoRA-adapted LLM backbone**: Applies LoRA (`gate_proj`, `down_proj`, `up_proj` by default) to a causal LM (`base_model`, e.g., Qwen2.5 or LLaMA) and passes the final hidden state through a linear classification head over all items for single-pass ranking.
- **Custom trainer**: `E4SRecTrainer` runs training (`pipeline_stage=training`) or checkpoint evaluation (`pipeline_stage=evaluation`) with `bf16` mixed precision and full/sampled retrieval metrics.

**Code layout**: [`src/recbole3/model/e4srec/`](../../../src/recbole3/model/e4srec/) (`config.py`, `data.py`, `model.py`, `trainer.py`) and [`configs/model/e4srec.yaml`](../../../configs/model/e4srec.yaml).

---

## Prerequisites

- Requires `transformers` and `peft` (e.g., `pip install -e '.[bigrec]'` or install `transformers` + `peft`).
- Optional: `bitsandbytes` if enabling `model.load_in_8bit=true` or `model.load_in_4bit=true`.
- Local path or Hugging Face Hub ID for a pretrained causal LM (`model.base_model`).

---

## Quick Run

### 1. Train & Evaluate E4SRec (Single Forward-Pass Ranking)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=e4srec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.base_model=/path/to/Qwen2.5-1.5B \
  runtime.output_dir=outputs/e4srec_instruments
```

### 2. Initialize with Pretrained CF Item Embeddings

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=e4srec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.base_model=/path/to/Qwen2.5-1.5B \
  model.item_embed_path=/path/to/cf_item_embeds.pkl \
  model.item_embed_dim=64 \
  runtime.output_dir=outputs/e4srec_instruments_cf
```

### 3. Evaluation Only from a Saved Checkpoint

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=e4srec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=none \
  model.base_model=/path/to/Qwen2.5-1.5B \
  model.pipeline_stage=evaluation \
  model.checkpoint_path=outputs/e4srec_instruments/checkpoints/best_model.pt \
  runtime.output_dir=outputs/e4srec_instruments_eval
```

---

## Key Configs

Full schema: [`configs/model/e4srec.yaml`](../../../configs/model/e4srec.yaml) and [`E4SRecConfig`](../../../src/recbole3/model/e4srec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.base_model` | `"Qwen/Qwen2.5-1.5B"` | Pretrained causal LM local path or HF Hub ID |
| `model.torch_dtype` | `bfloat16` | Model weight dtype |
| `model.device_map` | `auto` | HuggingFace device placement strategy |
| `model.load_in_8bit` | `false` | Whether to load the LLM with bitsandbytes 8-bit quantization |
| `model.load_in_4bit` | `false` | Whether to load the LLM with bitsandbytes 4-bit quantization |
| `model.use_gradient_checkpointing` | `true` | Activation checkpointing to reduce LLM VRAM |
| `model.lora_r` | `16` | LoRA rank |
| `model.lora_alpha` | `16` | LoRA scaling factor |
| `model.lora_target_modules` | `[gate_proj, down_proj, up_proj]` | Linear modules targeted by LoRA adapters |
| `model.item_embed_path` | `""` | Optional path to pretrained `.pkl` item embeddings (`[num_items, item_embed_dim]`) |
| `model.item_embed_dim` | `64` | Dimension of item collaborative embeddings |
| `model.history_max_length` | `20` | Maximum recent history items injected into the prompt |
| `model.pipeline_stage` | `training` | Execution stage: `training` or `evaluation` |
| `model.checkpoint_path` | `""` | Saved checkpoint path loaded when `pipeline_stage=evaluation` |
| `trainer.batch_size` | `8` | Training batch size (`mixed_precision=bf16`, `eval.exclude_history=false`) |
| `trainer.max_epochs` | `10` | Maximum training epochs |
| `trainer.optimizer.kwargs.lr` | `3e-4` | Optimizer learning rate |

---

## Notes & Pitfalls

- **Single-pass efficiency**: Unlike generative beam-search LLM recommenders, E4SRec outputs scores over all items in one forward pass, making full-catalog evaluation (`trainer.eval.protocol=full`) fast and strictly in-catalog.
- **No text metadata required**: Because E4SRec injects item ID embeddings directly rather than item titles, pass `dataset.metadata_mode=none` for faster dataset preparation.
- **Benchmark alignment**: `configs/model/e4srec.yaml` already matches the root [README](../../../README.md) benchmark defaults (`history_max_length=20`, `trainer.eval.exclude_history=false`).
