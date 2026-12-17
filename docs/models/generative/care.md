# CARE

> **Paper**: [*Bringing Reasoning to Generative Recommendation Through the Lens of Cascaded Ranking*](https://arxiv.org/abs/2602.03692) (Lin et al., arXiv 2026)

## Overview

**CARE** (*Cascaded Reasoning for Generative Recommendation*) bridges **generative recommendation** and **latent reasoning** on a Qwen2/Qwen2.5 causal LM backbone:

- **Multi-stage latent queries (`query_list`)**: Inserts learnable stage-specific latent reasoning tokens between the user's Semantic ID history (`|start_of_answer|`) and each target SID code position, trained with a query diversity regularizer (`query_div_scale`).
- **Cascaded hard progressive attention (`progressive_attn`, `progressive_list`)**: Applies a custom 4-D attention mask restricting earlier reasoning/decoding stages to progressive coarse-to-fine visibility, mirroring cascaded ranking.
- **Constrained beam search**: Decodes target item SIDs with trie-constrained beam search (`num_beams`, `filter_items=true`) and evaluates retrieval metrics on `test` (validation during training monitors `eval_loss`, matching upstream CARE).

**Code layout**: [`src/recbole3/model/care/`](../../../src/recbole3/model/care/) (`config.py`, `data.py`, `model.py`, `trainer.py`) and [`configs/model/care.yaml`](../../../configs/model/care.yaml).

---

## Prerequisites

- Install the `care` extra (**strictly `transformers>=4.44,<5.0`**):
  ```bash
  pip install -e '.[care]'
  ```
- A pretrained Qwen2 / Qwen2.5 causal LM checkpoint (`model.base_model`).
- A pre-built `sid_file` JSON keyed by 0-based RecBole item IDs (accepts either integer lists from `rqvae`/`letter` or textual CARE SID token lists).

---

## Quick Run

### 1. Single-GPU Training & Evaluation

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=care \
  dataset.category=Musical_Instruments \
  model.sid_file=outputs/rqvae_instruments/item_sids.json \
  model.base_model=/path/to/Qwen2.5-0.5B \
  trainer.batch_size=64 \
  trainer.eval_batch_size=8 \
  trainer.mixed_precision=bf16 \
  runtime.output_dir=outputs/care_instruments
```

### 2. Multi-GPU DDP Training

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu --num_processes=2 --mixed_precision=bf16 \
  -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=care \
  dataset.category=Musical_Instruments \
  model.sid_file=outputs/rqvae_instruments/item_sids.json \
  model.base_model=/path/to/Qwen2.5-0.5B \
  runtime.output_dir=outputs/care_instruments_ddp
```

---

## Key Configs

Full schema: [`configs/model/care.yaml`](../../../configs/model/care.yaml) and [`CAREConfig`](../../../src/recbole3/model/care/config.py).

| Key | Default (YAML) | Description |
|---|---|---|
| `model.sid_file` | `""` *(required)* | Path to SID JSON keyed by 0-based RecBole item IDs (int or textual token lists) |
| `model.backbone` | `qwen2` | Backbone type (`qwen2` or `tiger` T5 encoder-decoder) |
| `model.base_model` | `"Qwen/Qwen2.5-0.5B"` | Pretrained Qwen2/Qwen2.5 checkpoint path or HF Hub ID (used when `backbone=qwen2`) |
| `model.query_list` | `[1, 1, 1, 1]` | Number of learnable latent query tokens per SID code stage (must match SID length) |
| `model.progressive_list` | `[true, true, true, true]` | Progressive visibility flag per SID code stage (must match SID length) |
| `model.progressive_attn` | `true` | Whether to enable the cascaded progressive attention mask |
| `model.attention_strategy` | `hard` | Progressive attention masking strategy (only `hard` is supported) |
| `model.query_div_scale` | `0.3` | Weight for latent query diversity regularization loss |
| `model.num_beams` | `20` | Constrained beam-search width |
| `model.max_new_token` | `10` | Maximum number of tokens generated per constrained beam-search step |
| `model.filter_items` | `true` | Whether to filter beam-search outputs to valid catalog SIDs |
| `model.torch_dtype` | `float32` | Model master weight dtype (`float32` recommended alongside `trainer.mixed_precision=bf16`) |
| `trainer.batch_size` | `256` | Training batch size |
| `trainer.eval_batch_size` | `8` | Beam-search generation batch size during evaluation |
| `trainer.monitor` | `eval_loss` | Validation metric monitored for early stopping and best checkpoint (retrieval metrics run on `test`) |
| `trainer.save_and_eval_strategy` | `epoch` | Checkpoint save and validation evaluation schedule (`epoch` or `steps`) |
| `trainer.mixed_precision` | `bf16` | Accelerate mixed precision mode (`bf16` recommended with `float32` master weights) |

---

## Notes & Pitfalls

- **Transformers 4.x version pin**: `CAREModel` subclasses `Qwen2PreTrainedModel` and overrides Transformers 4.x `_beam_search`, `Qwen2DecoderLayer`, and `AttentionMaskConverter` internals. It requires `transformers>=4.44,<5.0` (upstream targets `4.49.0`) and is not compatible with Transformers 5.x.
- **Stage length must match SID length**: `len(model.query_list)` and `len(model.progressive_list)` must equal the number of SID tokens per item in `sid_file`.
- **Keep `eval_batch_size` small**: Beam search expands batch memory by `num_beams`; keeping `trainer.eval_batch_size=8` (or `4`) avoids OOM during test evaluation.
- **Validation metric**: During training, `CARETrainer` evaluates validation LM `eval_loss` (for speed and parity with upstream CARE) and runs full beam-search `Recall@K` / `NDCG@K` on the test split using the best checkpoint.
