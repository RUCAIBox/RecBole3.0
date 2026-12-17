# LlamaRec

> **Paper**: [*LlamaRec: Two-Stage Recommendation using Large Language Models for Ranking*](https://arxiv.org/abs/2311.02089) (Yue et al., PGAI@CIKM 2023)

## Overview

**LlamaRec** is a two-stage **LLM-based** recommendation framework (`LlamaRecPipeline`):

1. **Stage 1 — Fast Sequential Retrieval (`lrurec`)**: Retrieves top-`candidate_topk` (default 20) candidate items per user and saves them to `retrieved.pkl`. When `auto_stage1=true` and `retrieved_path` is missing, `LlamaRecPipeline` automatically trains [`lrurec`](lrurec.md) and generates `retrieved.pkl`.
2. **Stage 2 — Verbalizer-Based QLoRA LLM Ranker**: Formats user history titles and candidate titles labeled with index letters (`A`–`T`), fine-tunes a 4-bit NF4 QLoRA LLM (`load_in_4bit=true`), and ranks all candidates in a **single forward pass** using the next-token logits over the candidate index letters (verbalizer scoring).

**Code layout**: [`src/recbole3/model/llamarec/`](../../../src/recbole3/model/llamarec/) (`config.py`, `candidates.py`, `data.py`, `model.py`, `trainer.py`, `pipeline.py`) and [`configs/model/llamarec.yaml`](../../../configs/model/llamarec.yaml).

---

## Prerequisites

- Install the `llamarec` extra (`bitsandbytes>=0.41`, `peft>=0.7`, `transformers>=4.40,<6.0`):
  ```bash
  pip install -e '.[llamarec]'
  ```
- A local causal LLM checkpoint (`model.base_model` and `model.tokenizer_path`, e.g., Qwen2.5-3B or LLaMA-2-7B).
- Dataset with item `title` metadata (`dataset.metadata_mode=fields` on Amazon datasets, or `dataset=ml100k_retrieval`).

---

## Quick Run

### 1. End-to-End Training (Auto Stage-1 LRURec + Stage-2 QLoRA Ranker)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llamarec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.base_model=/path/to/Qwen2.5-3B \
  model.tokenizer_path=/path/to/Qwen2.5-3B \
  model.retrieved_path=outputs/llamarec_instruments/stage1/retrieved.pkl \
  model.auto_stage1=true \
  trainer.run_mode=training \
  runtime.output_dir=outputs/llamarec_instruments
```

### 2. Quick Sanity Check (Default `run_mode=sanity`)

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llamarec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.base_model=/path/to/Qwen2.5-3B \
  model.tokenizer_path=/path/to/Qwen2.5-3B \
  trainer.run_mode=sanity \
  runtime.output_dir=outputs/llamarec_sanity
```

### 3. Reuse Pre-Generated `lrurec` Candidates

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=llamarec \
  dataset.category=Musical_Instruments \
  dataset.metadata_mode=fields \
  model.base_model=/path/to/Qwen2.5-3B \
  model.tokenizer_path=/path/to/Qwen2.5-3B \
  model.auto_stage1=false \
  model.retrieved_path=outputs/lrurec_instruments/retrieved.pkl \
  trainer.run_mode=training \
  runtime.output_dir=outputs/llamarec_instruments_stage2
```

---

## Key Configs

Full schema: [`configs/model/llamarec.yaml`](../../../configs/model/llamarec.yaml), [`LlamaRecConfig`](../../../src/recbole3/model/llamarec/config.py), and [`LlamaRecTrainerConfig`](../../../src/recbole3/model/llamarec/trainer.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.base_model` | `"Qwen/Qwen2.5-3B"` | Pretrained causal LM path or HF Hub ID (`local_files_only=false` by default) |
| `model.tokenizer_path` | `"Qwen/Qwen2.5-3B"` | Tokenizer path or HF Hub ID |
| `model.auto_stage1` | `true` | Auto-run Stage-1 `lrurec` retrieval when `retrieved_path` is empty or missing |
| `model.retrieved_path` | `""` | Path to precomputed Stage-1 `retrieved.pkl` candidate artifact |
| `model.history_max_length` | `20` | Maximum recent history titles included in the prompt |
| `model.candidate_topk` | `20` | Number of Stage-1 candidates presented as choices (`A`–`T`) |
| `model.load_in_4bit` | `true` | Whether to enable QLoRA 4-bit quantization |
| `model.quant_type` | `nf4` | 4-bit quantization data type (`nf4` or `fp4`) |
| `model.use_double_quant` | `true` | Whether to enable nested double quantization for 4-bit weights |
| `model.lora_r` | `8` | LoRA rank |
| `model.lora_alpha` | `32` | LoRA scaling factor |
| `model.lora_target_modules` | `[q_proj, v_proj]` | Linear modules targeted by LoRA adapters |
| `model.negative_sample_size` | `19` | Training negatives sampled per positive (`1 + 19 = 20` choices) |
| `model.train_on_inputs` | `false` | Whether to include prompt tokens in SFT loss (`false` computes response-only loss) |
| `trainer.run_mode` | `training` | Execution mode: `training`, `sanity` (tiny smoke check), `evaluation`, or `trace` |
| `trainer.batch_size` | `8` | Effective global training batch size |
| `trainer.micro_batch_size` | `1` | Per-step micro-batch size for gradient accumulation |
| `trainer.learning_rate` | `0.0001` | Learning rate for `paged_adamw_32bit` |

---

## Notes & Pitfalls

- **Quick smoke checks**: Pass `trainer.run_mode=sanity` to run a tiny 3-sample / 2-step smoke check before launching full `trainer.run_mode=training`.
- **Offline loading**: Set `model.base_model=/local/path model.tokenizer_path=/local/path model.local_files_only=true` when running without Hugging Face Hub access.
- **Title metadata required**: Pass `dataset.metadata_mode=fields` on Amazon datasets so `item_table` contains the `title` column.
- **Verbalizer scoring without generation**: LlamaRec ranks candidates from a single forward pass over letter token logits (`A`–`T`), avoiding autoregressive decoding latency and invalid item outputs.
