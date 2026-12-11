# LC-Rec

> **Paper**: [*Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation*](https://arxiv.org/abs/2311.09049) (Zheng et al., ICDE 2024)

## Overview

**LC-Rec** (*Language and Collaborative Semantics Recommendation*) bridges **generative recommendation** and **LLM-based recommendation** by extending a pretrained causal LLM's vocabulary with Semantic ID tokens and performing multi-task instruction tuning:

- **Token expansion**: Loads item Semantic IDs from `sid_file`, adds SID tokens to the LLM tokenizer/embeddings, and fine-tunes either all parameters (`use_lora=false`) or LoRA adapters with trainable `embed_tokens` and `lm_head` (`lora_modules_to_save`).
- **Multi-task alignment SFT**: Combines sequential SID prediction with collaborative/semantic alignment tasks built from item titles and descriptions (`item_title_field`, `item_description_field`), trained via Hugging Face `Trainer` inside `LCRecPipeline`.
- **Constrained beam-search evaluation**: Evaluates across selected sequential prompt templates (`test_prompt_ids`) using beam search (`num_beams`) and reports `recall@k` and `ndcg@k`.

**Code layout**: [`src/recbole3/model/lcrec/`](../../../src/recbole3/model/lcrec/) (`config.py`, `data.py`, `prompts.py`, `trainer.py`, `pipeline.py`) and [`configs/model/lcrec.yaml`](../../../configs/model/lcrec.yaml).

---

## Prerequisites

- Install the `lc-rec` extra (`peft<0.19.0`, `flash-attn`) plus `transformers`:
  ```bash
  pip install -e '.[lc-rec,tiger]'
  ```
- A pretrained causal LLM checkpoint (`model.model_name_or_path`, e.g., Qwen2.5 or LLaMA).
- A pre-built `sid_file` JSON mapping 0-based RecBole item IDs to SID lists (from [`rqvae`](rqvae.md) or [`letter`](letter.md)).
- Dataset metadata providing `title` and `description` (`dataset.metadata_mode=fields`).

---

## Quick Run

### 1. Multi-Task SFT + Evaluation (Full Fine-Tuning)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lcrec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.sid_file=outputs/rqvae_instruments/item_sids.json \
  model.model_name_or_path=/path/to/Qwen2.5-1.5B \
  runtime.output_dir=outputs/lcrec_instruments
```

### 2. LoRA Fine-Tuning (Lower VRAM)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lcrec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.sid_file=outputs/rqvae_instruments/item_sids.json \
  model.model_name_or_path=/path/to/Qwen2.5-1.5B \
  model.use_lora=true \
  model.gradient_checkpointing=true \
  runtime.output_dir=outputs/lcrec_instruments_lora
```

### 3. Evaluation Only from a Saved Checkpoint

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=lcrec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.sid_file=outputs/rqvae_instruments/item_sids.json \
  model.model_name_or_path=/path/to/Qwen2.5-1.5B \
  model.pipeline_stage=evaluation \
  model.model_checkpoint_path=outputs/lcrec_instruments/checkpoint \
  runtime.output_dir=outputs/lcrec_instruments_eval
```

---

## Key Configs

Full schema: [`configs/model/lcrec.yaml`](../../../configs/model/lcrec.yaml) and [`LCRecConfig`](../../../src/recbole3/model/lcrec/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.sid_file` | `""` *(required)* | Path to 0-based `item_sids.json` |
| `model.model_name_or_path` | `"Qwen/Qwen2.5-1.5B"` | Base causal LLM local path or HF Hub ID |
| `model.attn_implementation` / `torch_dtype` | `sdpa` / `bfloat16` | Attention backend (`sdpa`, `eager`, or `flash_attention_2`) and weight dtype |
| `model.use_lora`, `lora_r`, `lora_alpha` | `false`, `8`, `32` | Toggle LoRA; keeps `lora_modules_to_save: [embed_tokens, lm_head]` trainable for new SID tokens |
| `model.max_item_seq_len` / `max_source_length` | `20` / `1024` | Recent history window and max prompt token length |
| `model.train_batch_size` / `num_train_epochs` / `learning_rate` | `16` / `4` / `2e-5` | HF `Trainer` optimization settings (`deepspeed` also supported) |
| `model.num_beams` / `test_prompt_ids` / `topk` | `20` / `"0,1"` / `[5, 10, 20]` | Beam width, evaluated prompt template IDs (`"all"` or comma-separated), and Top-K cutoffs |
| `model.pipeline_stage` / `model_checkpoint_path` | `training` / `null` | `training` (SFT + eval) or `evaluation` (eval saved checkpoint) |

---

## Notes & Pitfalls

- **Keep `eval_dataloader_num_workers=0`**: The evaluation dataset mutates `prompt_id` in-process across prompt templates; setting `eval_dataloader_num_workers > 0` breaks prompt iteration.
- **LoRA `target_modules`**: Defaults to `[q_proj, k_proj, v_proj, o_proj]` (compatible with Qwen2/LLaMA); adjust if using a different backbone architecture.
- **Metadata fields required**: Alignment tasks read `title` and `description` from `item_table`; pass `dataset.metadata_mode=fields` so those columns are parsed cleanly.
