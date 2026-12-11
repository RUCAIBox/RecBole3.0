# Architecture

RecBole3.0 is a modular recommendation research toolkit built around explicit component registration, Hydra configuration, and DataFrame-backed intermediate splits.

## High-Level Execution Flow

```text
python -m recbole3.run <hydra overrides>
  └── compose_config() → run_experiment(cfg)
        └── MODEL_TABLE[model.name].pipeline_cls(cfg, model_spec).run()
              ├── 1. Parse RuntimeConfig, dataset/model/trainer configs
              ├── 2. Resolve DATASET_TABLE[dataset.name] → Dataset(cfg)
              ├── 3. Instantiate Model(cfg) and Trainer(trainer_cfg)
              ├── 4. task_data = dataset.prepare(eval_config=trainer.config.eval)
              ├── 5. prepared_data = ModelDataset.from_task_dataset(task_data, model_cfg)  # optional
              └── 6. trainer.run(model, prepared_data, output_dir=runtime.output_dir)
                       ├── fit()       # epochs, validation, early stopping, checkpointing
                       └── evaluate()  # best-checkpoint reload + test metrics
```

---

## Core Modules

### Configuration & Entry Point (`config.py`, `run.py`, `utils.py`)

- [`configs/config.yaml`](../configs/config.yaml) defines `AppConfig` with `runtime` (`RuntimeConfig`: `seed`, `device`, `output_dir`) plus optional `dataset`, `model`, and `trainer` blocks.
- `instantiate_dataclass()` recursively coerces OmegaConf dicts into typed dataclasses and rejects unknown keys.
- `run.py` composes the Hydra config and dispatches to `model_spec.pipeline_cls(cfg, model_spec).run()`.
- `LazyImport(module, attr)` in [`src/recbole3/utils.py`](../src/recbole3/utils.py) defers optional heavy imports (`transformers`, `peft`, `fbgemm-gpu`, etc.) until a model is actually selected.

### Pipeline (`pipeline.py`)

The default [`Pipeline`](../src/recbole3/pipeline.py) orchestrates dataset preparation, optional model-side data transforms, runtime device setup (`ACCELERATE_TORCH_DEVICE` for single-process runs; `runtime.device=auto` for DDP), training/evaluation, and YAML summary printing.

Models whose workflows diverge from standard PyTorch training loops register a custom `pipeline_cls` in `MODEL_TABLE` (e.g., `BIGRecPipeline`, `LCRecPipeline`, `MiniOneRecPipeline`, `LlamaRecPipeline`, `LLMRankPipeline`, `LLM4RSPipeline`, `AgentCFPipeline`, `AgentCFPPPipeline`, `STARecPipeline`, `RankMixerPipeline`).

---

## Data Layer (`src/recbole3/dataset/`)

The data layer separates **source-specific parsing** from **task-level preparation**:

| Component | Responsibility |
|---|---|
| `DatasetConfig` & `SplitConfig` | Source fields + shared split settings (`strategy`, `order`, `per_user`, holdout counts / ratios, `seed`) |
| `BaseDatasetParser` | Downloads raw snapshots, manages caches via `DatasetCache` (JSONL), normalizes into `ParsedData(interactions, user_table, item_table)` |
| `BaseTaskDataset` | Remaps raw IDs to 0-based framework IDs, synthesizes missing entity tables, orders & splits interactions, constructs eval frames |
| `FrameDataset` | `torch.utils.data.Dataset` wrapping a pandas DataFrame; `__getitems__` returns a DataFrame slice directly to the collator |
| `candidates.py` | Shared candidate generation (`random`, `bm25`, or any registered retrieval backbone) for LLM rerankers and agents |

### Key Data Contracts

- **0-based real IDs**: Framework `user_id` and `item_id` start at `0` with no reserved padding slot. `get_num_items()` counts only real items; models that require a padding or offset ID (e.g., `HSTU`, `ReaRec`, `LARES`) manage it internally.
- **Schema columns** (`dataset/utils.py`): `USER_ID`, `ITEM_ID`, `TIMESTAMP`, `LABEL`, `SEEN_ITEM_IDS`, `CANDIDATE_ITEM_IDS`. Extra columns from parsers (e.g., `title`, `metadata_text`, `overall`) are preserved end-to-end.
- **Task inference**: `BaseTaskDataset.task` is `"ranking"` for `protocol="labeled"` and `"retrieval"` for `"full"` / `"sampled"`.
- **Retrieval eval frames**: Built from positive interactions only. `seen_item_ids` stores first-seen unique histories carried across splits (`train` → `valid` → `test`). Under `sampled`, `candidate_item_ids` stores equal-width tuples with the target item first.
- **Explicit registration**: All 6 built-in datasets (`amazon2023_retrieval`, `amazon2014_retrieval`, `ml100k_retrieval`, `avazu_ctr`, `agentcf`, `agentcfpp_cross`) are registered in `DATASET_TABLE` ([`src/recbole3/dataset/__init__.py`](../src/recbole3/dataset/__init__.py)).

---

## Model Layer (`src/recbole3/model/`)

### Core Interfaces (`base.py`, `sequential.py`)

- `ModelConfig`: base dataclass with `name`. `SequentialModelConfig` adds `history_max_length`.
- `BaseCollator`: `DataLoader.collate_fn` boundary that turns DataFrame slices into model-ready tensor batches.
- `BaseModel(nn.Module)`:
  - `ensure_initialized(prepared_data)`: lazy parameter init once `num_items` / tables are known.
  - `build_train_collator(prepared_data)` / `build_eval_collator(prepared_data)`.
  - `forward(batch)` and `compute_loss(batch, outputs)`.
- Task subclasses:
  - `BaseRankingModel.predict(model_inputs) -> Tensor [B]`
  - `BaseRetrievalModel.predict(model_inputs, *, k, candidate_item_ids, exclude_item_ids, exclude_mask) -> Tensor [B, k]`
- `BaseModelDataset`: clones a prepared `BaseTaskDataset` via `from_task_dataset(task_data, model_config=...)` and applies model-specific split transforms in `_build_model_datasets()`.
  - `BaseSequentialModelDataset` builds prefix `history_item_ids` across `train → valid → test` using `build_history_item_ids()`.

### Registration (`MODEL_TABLE`)

```python
@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_cls: type[BaseModel] | LazyImport | Any
    config_cls: type[ModelConfig]
    model_data_cls: type[BaseModelDataset[Any, Any]] | None = None
    trainer_cls: type[Trainer] = Trainer
    trainer_config_cls: type[TrainerConfig] = TrainerConfig
    pipeline_cls: type[Pipeline] | LazyImport = Pipeline
```

There is no auto-discovery: all 22 models are explicitly wired in `MODEL_TABLE` ([`src/recbole3/model/__init__.py`](../src/recbole3/model/__init__.py)). See [Model Index](models/README.md) for the full catalog organized across the 5 paradigms.

---

## Training & Logging (`trainer.py`, `trainer_config.py`, `logger.py`)

### Standard `Trainer`

`Trainer` drives PyTorch training with Hugging Face `accelerate`:
- DataLoader construction (`build_dataloader`, supporting separate `eval_batch_size` overrides in subclasses or configs).
- Mixed precision, gradient accumulation, optimizer & scheduler construction (`step` or `epoch` interval, including `ReduceLROnPlateau`).
- End-of-epoch validation every `eval_steps`, monitor-driven early stopping (`early_stopping`), and `best_model.pt` / `last_model.pt` checkpointing.
- `run()` executes `fit()`, reloads the best checkpoint when available, and evaluates on `test`.

Models with specialized optimization loops (e.g., `ETEGRecTrainer`, `CARETrainer`, `LARESTrainer`, `ReaRecTrainer`, `RQVAETrainer`, `LETTERTrainer`, `RPGTrainer`, `E4SRecTrainer`, `LRURecTrainer`) subclass `Trainer` and optionally `TrainerConfig`.

### `TrainingLogger`

Writes structured run logs on rank 0 to `<output_dir>/logs/<model>_<dataset>_<category>_<timestamp>.log`, capturing config trees, parameter counts, dataset split statistics, per-epoch metrics, early stopping markers, and final test results.

---

## Evaluation Layer (`src/recbole3/evaluation/`)

`create_evaluation_method(eval_config)` dispatches by `EvalConfig.protocol`:

| Protocol | Method Class | Eval Data Contract | Built-in Metrics |
|---|---|---|---|
| `labeled` | `LabeledEvaluationMethod` | `RankingEvalData(scores, labels, group_ids)` | `auc`, `gauc`, `logloss` |
| `sampled` | `SampledEvaluationMethod` | `RetrievalEvalData(pred_item_ids, target_item_ids, target_mask)` | `recall@k`, `ndcg@k`, `mrr@k` |
| `full` | `FullEvaluationMethod` | `RetrievalEvalData(pred_item_ids, target_item_ids, target_mask)` | `recall@k`, `ndcg@k`, `mrr@k` |

In `full` evaluation with `exclude_history=true`, `FullEvaluationMethod` passes each row's `seen_item_ids` as `exclude_item_ids` / `exclude_mask` to `model.predict()`, and the model masks seen items before selecting top-K.

---

## Design Invariants

1. **DataFrames down to the collator**: Prepared splits remain pandas DataFrames until `BaseCollator` converts each batch to tensors.
2. **Explicit wiring**: Every dataset and model is declared in `DATASET_TABLE` / `MODEL_TABLE` with `LazyImport` protecting optional extras.
3. **Strict boundary separation**: Parsers own raw downloads and caching; task datasets own remapping and splits; model datasets own feature/history construction; collators own tensorization.
4. **No cross-split leakage**: Histories (`seen_item_ids`, `history_item_ids`) are built strictly forward from `train` → `valid` → `test`.
