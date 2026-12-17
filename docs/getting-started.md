# Getting Started

RecBole3.0 uses Hydra for configuration composition with an intentionally thin CLI (`python -m recbole3.run ...`). Every command-line argument is passed directly to `hydra.compose(overrides=[...])`.

> **Note:** `python -m recbole3.run` accepts standard Hydra override syntax (`group=name`, `key.subkey=value`, `+new.key=value`), and does not expose Hydra CLI flags such as `--cfg` or `--multirun`.

---

## 1. Installation

Requires Python 3.10+ and PyTorch 2.1+. From the repository root:

```bash
pip install -e '.[dev]'
```

Install optional extras depending on the datasets and models you plan to run:

| Extra | Packages | Used By |
|---|---|---|
| `dev` | `pytest>=8.0` | Unit tests |
| `modelscope` | `modelscope[datasets]==1.34.0` | `amazon2023_retrieval` (`download_source=modelscope`) |
| `huggingface` | `datasets>=3,<4.0` | `amazon2023_retrieval` (`download_source=huggingface`), `agentcfpp_cross` |
| `hstu` | `fbgemm-gpu` | `hstu`, `rearec` (`backbone=hstu`), HSTU CF export tools |
| `rqvae` | `sentence-transformers` | `rqvae` |
| `letter` | `sentence-transformers`, `k-means-constrained` | `letter` |
| `tiger` | `transformers>=4.40,<6.0` | `tiger` |
| `etegrec` | `transformers>=4.39,<6.0` | `etegrec` |
| `care` | `transformers>=4.44,<5.0` | `care` (requires Transformers 4.x Qwen2 internals) |
| `lc-rec` | `peft<0.19.0`, `flash-attn` | `lcrec` |
| `minionerec` | `bitsandbytes`, `sentence-transformers`, `transformers>=4.40`, `trl>=0.15` | `minionerec` |
| `bigrec` | `transformers>=4.40,<6.0`, `peft>=0.9.0,<0.19.0`, `tqdm>=4.60.0` | `bigrec` (+ `vllm>=0.6.4` for offline beam-search eval) |
| `llamarec` | `bitsandbytes>=0.41`, `peft>=0.7`, `transformers>=4.40,<6.0` | `llamarec` |
| `llmrank` | `nltk>=3.8`, `tqdm>=4.60.0`, `transformers>=4.37.0`, `jinja2>=3.0.0`, `openai>=1.0.0` | `llmrank` |
| `starec` | `openai>=1.0.0` | `starec` |

Example for Amazon 2023 + HSTU:

```bash
pip install -e '.[dev,modelscope,hstu]'
# or with Hugging Face as the download source:
pip install -e '.[dev,huggingface,hstu]'
```

---

## 2. Running Experiments

### Minimal Command

Always specify both a `dataset` and a `model` config group (filenames under [`configs/dataset/`](../configs/dataset/) and [`configs/model/`](../configs/model/)). Each model config injects its matching `trainer` defaults automatically.

```bash
python -m recbole3.run dataset=amazon2023_retrieval model=hstu
```

### Overriding Parameters

Override any nested field in `dataset`, `model`, `trainer`, or `runtime`:

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=hstu \
  dataset.category=Musical_Instruments \
  dataset.kcore=5core \
  model.history_max_length=20 \
  trainer.max_epochs=100 \
  trainer.batch_size=128 \
  trainer.optimizer.kwargs.lr=1e-3 \
  trainer.eval.protocol=full \
  trainer.eval.exclude_history=false \
  runtime.device=cuda:0 \
  runtime.output_dir=outputs/hstu_instruments
```

Quote shell-sensitive values such as lists (`model.eval_topk='[5,10]'`). Use `+` when adding a key not present in the base YAML.

### Multi-GPU (DDP) Launch

Standard `Trainer`-based models use Hugging Face `accelerate`. Leave `runtime.device=auto` (default) when launching with `accelerate launch`:

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu \
  --num_processes=2 \
  --mixed_precision=no \
  --main_process_port=29500 \
  -m recbole3.run \
  dataset=amazon2023_retrieval \
  model=hstu \
  runtime.output_dir=outputs/hstu_ddp
```

> **Note:** Setting `runtime.device=cuda:0` under `accelerate launch` or `torchrun` raises a `ValueError`. Always keep `runtime.device=auto` in distributed runs.

### Outputs, Logs, and Checkpoints

All artifacts are written under `runtime.output_dir` (defaults to `outputs/${model.name}/${now:%Y-%m-%d_%H-%M-%S}`):

- `<output_dir>/checkpoints/best_model.pt` and `last_model.pt` (when checkpointing is enabled)
- `<output_dir>/logs/<model>_<dataset>_<category>_<timestamp>.log` (structured `TrainingLogger` output, rank 0 only)

---

## 3. Built-in Datasets

Registered datasets live in [`DATASET_TABLE`](../src/recbole3/dataset/__init__.py) with YAML defaults in [`configs/dataset/`](../configs/dataset/):

| Dataset | Task | Default Split | Data Source & Key Options |
|---|---|---|---|
| `amazon2023_retrieval` | Retrieval | Per-user chronological LOO | Amazon Reviews 2023 (`download_source`: `modelscope` or `huggingface`; `category`: default `Musical_Instruments`; `kcore`: `5core`/`full`; `metadata_mode`: `sentence`/`fields`/`none`; optional `start_date`/`end_date`, `clean_catalog`, `source_path`) |
| `amazon2014_retrieval` | Retrieval | Per-user chronological LOO | Amazon Reviews 2014 (`download_source`: `snap`; `category`: default `Beauty`; `metadata_mode`: `sentence`/`fields`/`none`) |
| `ml100k_retrieval` | Retrieval | Per-user chronological LOO | Local preprocessed MovieLens-100K pickle (`mapping_source`) |
| `avazu_ctr` | Ranking | Global chronological ratio | Local Avazu CTR CSVs (`train_path`, `valid_path`, `test_path`, `hash_size`) |
| `agentcf` | Retrieval | Per-user chronological LOO | Local AgentCF files (`data_dir`, `dataset_name`, `item_file`, `candidate_file_suffix`) |
| `agentcfpp_cross` | Retrieval | Per-user chronological LOO | Cross-domain Amazon 2023 via HF Hub (`source=amazon2023`, `domain_list`, `max_users`) or local CSVs (`source=local_csv`) |

Common dataset options:
- `dataset.download_dir` / `dataset.processed_dir`: cache roots for raw snapshots and parsed JSONL frames.
- `dataset.refresh_cache=true`: force rebuilding parser caches.
- `dataset.metadata_mode=none`: skip item metadata download when only interaction IDs are needed.
- `dataset.start_date` / `dataset.end_date`: optional inclusive start / exclusive end UTC time window filter (supports both millisecond and second timestamps across all timestamped datasets).
- `dataset.split`: controls `strategy` (`leave_one_out` or `ratio`), `order` (`chronological` or `random`), `per_user`, holdout counts (`valid_holdout_num`, `test_holdout_num`), or split weights (`train_ratio`, `valid_ratio`, `test_ratio`).

### Global Temporal Splits (8:1:1)

Any retrieval dataset with timestamps supports global chronological ratio splitting via `dataset.split.strategy=ratio dataset.split.order=chronological dataset.split.per_user=false` (with customizable `train_ratio` / `valid_ratio` / `test_ratio`, defaulting to `0.8 / 0.1 / 0.1`). For each user, the first interaction serves as initial history and each subsequent interaction forms a timestamped next-item request ordered globally by timestamp; sequence truncation is controlled uniformly by each model's `model.history_max_length`.

For the standardized Amazon Reviews 2023 temporal benchmarks (5-core reviews + catalog quality filtering via `clean_catalog=true` and `metadata_mode=fields`), two Hydra presets live under [`configs/experiment/`](../configs/experiment/):

- `+experiment=amazon2023_ts_instruments`: `Musical_Instruments` (`2022-04-01` to `2023-10-01`, 10,320 items, 27,498 / 3,437 / 3,438 requests)
- `+experiment=amazon2023_ts_games`: `Video_Games` (`2021-01-01` to `2023-10-01`, 10,144 items, 50,801 / 6,350 / 6,351 requests)

Both presets share the same `modelscope` / `huggingface` raw cache as `amazon2023_retrieval`, and also accept `dataset.source_path` pointing to a local directory with raw gzip files or a prepared `DatasetDict` (requires `.[huggingface]`).
[BIGRec](models/llm/bigrec.md) fills missing titles from the brand or store and model number to keep catalog IDs stable.

```bash
python -m recbole3.run +experiment=amazon2023_ts_instruments model=bigrec model.sample_num=1024 \
  model.eval_user_num=-1 model.num_train_epochs=12 model.learning_rate=1e-4 model.history_max_length=10 \
  runtime.output_dir=outputs/bigrec_ts_instruments
python -m recbole3.run +experiment=amazon2023_ts_games model=bigrec model.sample_num=1024 \
  model.eval_user_num=-1 runtime.output_dir=outputs/bigrec_ts_games
```

For [MiniOneRec](models/generative/minionerec.md), reuse TIGER's RQ-VAE codes
with the same zero-based item IDs in MiniOneRec format, or build a map as below.
Keep that map across stages. GRPO uses each row's target even when histories
repeat. Set `model.exclude_history=true` for beam-50 retrieval.

```bash
python -m recbole3.run +experiment=amazon2023_ts_games model=rqvae model.text_field=title \
  model.sid_output_format=minionerec_index model.sid_output_file=item.index.json \
  runtime.output_dir=outputs/rqvae_games
python -m recbole3.run +experiment=amazon2023_ts_games model=minionerec model.pipeline_stage=sft \
  model.sid_file=outputs/rqvae_games/item.index.json model.exclude_history=true \
  runtime.output_dir=outputs/minionerec_games_sft
```

### Shared Candidate Generation

Prompt-based rerankers and agents (`llmrank`, `llm4rs`, `starec`) share candidate construction via [`src/recbole3/dataset/candidates.py`](../src/recbole3/dataset/candidates.py), supporting:
- `random`: uniform negative sampling excluding `seen_item_ids`
- `bm25`: lexical retrieval over item text and user history text
- Any registered retrieval backbone (e.g., `candidate_source=hstu`): loads a checkpoint or auto-trains the backbone and exports top-K candidate lists with caching under `model.candidate_cache_dir`.

---

## 4. Evaluation Protocols & Fair Benchmarking

Evaluation is configured under `trainer.eval`:

| Protocol | Task | Supported Metrics | Behavior |
|---|---|---|---|
| `full` | Retrieval | `recall`, `ndcg`, `mrr` (with `ks`) | Ranks all items (`0 .. num_items-1`); optionally masks `seen_item_ids` when `exclude_history=true` |
| `sampled` | Retrieval | `recall`, `ndcg`, `mrr` (with `ks`) | Ranks target + `neg_sampling_num` deterministic negatives (`candidate_seed`) |
| `labeled` | Ranking | `auc`, `gauc`, `logloss` | Evaluates per-row predicted scores against binary labels |

### Benchmark Alignment Settings

To match the benchmark tables reported in the root [README](../README.md) on Amazon 2023 (`Musical_Instruments`, `Industrial_and_Scientific`), align these three knobs across models:

```yaml
model:
  history_max_length: 20
trainer:
  eval:
    protocol: full
    exclude_history: false
```

> **Tip:** Built-in model YAMLs are pre-aligned with these defaults (`history_max_length: 20`, `exclude_history: false`); still pass explicit overrides when using custom configs or switching evaluation protocols.

---

## 5. Built-in CLI Tools

Multi-stage models ship standalone preparation tools under [`src/recbole3/tools/`](../src/recbole3/tools/):

| Command | Purpose | Used By |
|---|---|---|
| `python -m recbole3.tools.generate_letter_cf_hstu` | Train HSTU once and export collaborative item embeddings (`.pt`) | `letter` |
| `python -m recbole3.tools.generate_etegrec_cf_hstu` | Train HSTU once and export collaborative item embeddings (`.npy`) | `etegrec` |
| `python -m recbole3.tools.pretrain_etegrec_rqvae` | Pretrain standalone ETEGRec RQ-VAE tokenizer checkpoint | `etegrec` |
| `python -m recbole3.tools.starec_training` | Subcommands `split-users`, `export-sft`, `export-rl` for STARec traces | `starec` |

Pass `--help` to any tool to inspect its CLI flags; each tool also accepts trailing Hydra overrides (`dataset=...`, `model.*=...`, `trainer.*=...`).

---

## 6. Python API

You can invoke the same Hydra composition and execution flow programmatically:

```python
from recbole3.run import compose_config, run_experiment

cfg = compose_config(
    overrides=[
        "dataset=amazon2023_retrieval",
        "model=hstu",
        "dataset.category=Musical_Instruments",
        "trainer.max_epochs=2",
    ]
)
result = run_experiment(cfg)
```

---

## 7. Common Issues

- **`Missing dataset/model configuration`**: Pass both `dataset=...` and `model=...` explicitly.
- **`Could not override 'trainer'`**: `trainer` is not a standalone Hydra group; select `model=...` and override fields such as `trainer.max_epochs=10`.
- **Missing optional package (`fbgemm-gpu`, `transformers`, `modelscope`, `datasets`, `vllm`)**: Install the corresponding extra from Section 1 (`pip install -e '.[<extra>]'`).
- **`Category '...' does not provide 5-core reviews`**: Switch to `dataset.kcore=full` or pick a category with a 5-core split.
- **Slow dataset download with `metadata_mode=sentence`**: Pass `dataset.metadata_mode=none` for pure ID-based sequential models (e.g., `hstu`, `lsrm`, `rearec`, `lares`).
- **Next steps**: Browse the [Model Index](models/README.md), read the [Architecture](architecture.md), or follow [Examples](../examples/README.md) for multi-stage recipes.
