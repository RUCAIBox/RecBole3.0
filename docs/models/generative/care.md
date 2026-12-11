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
| `model.backbone` / `base_model` | `qwen2` / `"Qwen/Qwen2.5-0.5B"` | Backbone type (`qwen2` or `tiger` T5 encoder-decoder) and pretrained Qwen2/Qwen2.5 checkpoint |
| `model.query_list` / `progressive_list` | `[1, 1, 1, 1]` / `[true, true, true, true]` | Learnable latent query token count and progressive visibility flag per SID code stage (must match SID length) |
| `model.progressive_attn` / `attention_strategy` | `true` / `hard` | Enable cascaded hard progressive attention mask (only `hard` is supported) |
| `model.query_div_scale` | `0.3` | Weight for latent query diversity regularization loss |
| `model.num_beams` / `max_new_token` / `filter_items` | `20` / `10` / `true` | Constrained beam-search parameters and catalog filtering |
| `trainer.batch_size` / `eval_batch_size` | `256` / `8` | Separate training batch size and beam-search generation batch size |
| `trainer.monitor` / `save_and_eval_strategy` | `eval_loss` / `epoch` | Monitors validation LM loss for early stopping/best checkpoint; retrieval metrics run on `test` |
| `trainer.mixed_precision` / `model.torch_dtype` | `bf16` / `float32` | Accelerate mixed precision (`bf16` recommended with `float32` master weights) |

---

## Notes & Pitfalls

- **Transformers 4.x version pin**: `CAREModel` subclasses `Qwen2PreTrainedModel` and overrides Transformers 4.x `_beam_search`, `Qwen2DecoderLayer`, and `AttentionMaskConverter` internals. It requires `transformers>=4.44,<5.0` (upstream targets `4.49.0`) and is not compatible with Transformers 5.x.
- **Stage length must match SID length**: `len(model.query_list)` and `len(model.progressive_list)` must equal the number of SID tokens per item in `sid_file`.
- **Keep `eval_batch_size` small**: Beam search expands batch memory by `num_beams`; keeping `trainer.eval_batch_size=8` (or `4`) avoids OOM during test evaluation.
- **Validation metric**: During training, `CARETrainer` evaluates validation LM `eval_loss` (for speed and parity with upstream CARE) and runs full beam-search `Recall@K` / `NDCG@K` on the test split using the best checkpoint.
