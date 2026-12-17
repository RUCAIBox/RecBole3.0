# R²ec

> **Paper**: [*R²ec: Towards Large Recommender Models with Reasoning*](https://arxiv.org/abs/2505.16994) (You et al., NeurIPS 2025)

## Overview

[Configuration](../../../configs/model/r2ec.yaml) · [Model](../../../src/recbole3/model/r2ec/model.py) · [RecPO](../../../src/recbole3/model/r2ec/trainer.py)

**R²ec** is an LLM-based recommender that generates user preference profiles
and ranks items with a shared Gemma encoder. `R2ecPipeline` manages data
preparation, RecPO training and evaluation. It adapts the Gemma path from
[RRec 449a544](https://github.com/YRYangang/RRec/tree/449a544bd7df2314fba2c0d594da083f2562248b)
under its [MIT license](../../../src/recbole3/model/r2ec/__init__.py).
All training code runs inside RecBole3.0.

## Prerequisites

Use Linux, Python 3.11 and a local copy of the gated Gemma-2-2B-IT base
model and tokenizer. Install PyTorch 2.5.1 for CUDA 12.1 and the model
extra in the same environment. Run the commands from the repository root.

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[r2ec]"
export GEMMA=/path/to/gemma-2-2b-it
```

Preparation alone needs only `pip install -e ".[huggingface]"`. Use the temporal split
presets `+experiment=amazon2023_ts_instruments` or `+experiment=amazon2023_ts_games`
(backed by `amazon2023_retrieval`). The [dataset loader](../../getting-started.md#3-built-in-datasets)
downloads the Amazon 2023 files via ModelScope/HuggingFace or accepts `dataset.source_path`
pointing to local raw gzip files or a prepared DatasetDict. Use a fresh output directory for each command.

The raw preprocessing script deduplicated descriptions with Python sets.
To match its ordering, preparation uses a standard-library subprocess with
hash seed 42. It reuses the active interpreter for a matching string hash.
Otherwise, put CPython 3.10 (Instruments, siphash24) or 3.11 (Games, siphash13)
on PATH. Only the main environment needs RecBole. A matching DatasetDict
or a saved per-catalog permutation file (`model.description_order`) skips
this step. Training verifies the catalog SHA-256 before launching GPU workers.

```bash
python -m recbole3.run +experiment=amazon2023_ts_games model=r2ec model.stage=prepare \
  runtime.output_dir=outputs/games_prepare
```

## Quick Run

Expose three training GPUs and a fourth GPU for generation. The pipeline
launches Accelerate with the packaged ZeRO-2 configuration. Each rank
processes eight requests per step. The worker samples four profiles per
request with temperature 1.5, top-k 200 and a limit of 512 new tokens.
RecPO relabels the highest-reward profile. LoRA uses rank 4 and alpha 128
on the seven attention and MLP projections. The learning rate is 1e-5
after 32 warmup steps. The training limit is three epochs.

```bash
for domain in instruments games; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 python -m recbole3.run model=r2ec \
    +experiment=amazon2023_ts_${domain} model.stage=training model.base_model="$GEMMA" \
    runtime.seed=42 runtime.output_dir=outputs/r2ec_${domain}
done
```

## Key Configs

See [r2ec.yaml](../../../configs/model/r2ec.yaml) for all defaults.

| Key | Default | Effect |
|---|---|---|
| `model.stage` | `prepare` | Choose `prepare`, `training`, `evaluation` or `report` |
| `model.base_model` | `null` | Local Gemma-2-2B-IT directory for training |
| `model.learning_rate` | 1e-5 | Learning rate after warmup |
| `model.num_train_epochs` | 3 | Maximum training epochs |
| `model.early_stopping_patience` | 3 | Consecutive checks without a higher validation NDCG@10 |
| `model.resume_checkpoint` | `null` | Complete DeepSpeed checkpoint to resume |

Validation runs every 143 steps for Instruments and 264 steps for Games.
The patience counter carries across restarts. Both datasets merge LoRA
into a copy from step zero and refresh generator weights before evaluation.

## Notes & Pitfalls

In-place BF16 merge and unmerge can change frozen weights. Keep the
synchronization policy consistent across resumes. Keep the validation winner
at its recorded path, including
the DeepSpeed `latest` file, model state and all three optimizer shards.
The trainer reloads those files at the end even if the winner predates the restart.
To resume, pass `model.resume_checkpoint=/path/to/fit/checkpoint-N`
and a new output directory. Original trajectories can vary with hardware,
sampling and process restarts.

### Check results

Each evaluation writes the test top 20 to `fit/rankings/test-N.jsonl`.
The pipeline checks the selected ranking against RecBole metrics, including
earlier winners on resume. A missing ranking from a previous run leaves
`ranking_verified=false` in the summary. Each
request has one target, so Recall equals Hit. Scores use the full catalog
with the history masked. To independently score a ranking, set `STEP`
to the selected step in `r2ec-training.json`.

```bash
python -m recbole3.run model=r2ec +experiment=amazon2023_ts_games model.stage=evaluation \
  model.predictions="outputs/r2ec_games/fit/rankings/test-${STEP}.jsonl" \
  runtime.output_dir=outputs/games_evaluation
```

The separate report stage reads the validation winner and its paired test
metrics from a saved Trainer state. It runs no inference.

```bash
python -m recbole3.run model=r2ec +experiment=amazon2023_ts_games model.stage=report \
  model.trainer_state=/path/to/checkpoint-N/trainer_state.json \
  runtime.output_dir=outputs/games_report
```
