# Developing Components

RecBole3.0 does not auto-discover components. Every dataset and model is wired explicitly via `DATASET_TABLE` or `MODEL_TABLE` and a matching YAML file under `configs/`.

---

## 1. Adding a Dataset

A new dataset requires 4 pieces plus a YAML config:

1. **`DatasetConfig` subclass** for source-specific options (split options live on `DatasetConfig.split`).
2. **`BaseDatasetParser` subclass** implementing `parse() -> ParsedData`.
3. **`BaseTaskDataset` subclass** binding `config_cls` and `parser_cls`.
4. **Registration** in `DATASET_TABLE` ([`src/recbole3/dataset/__init__.py`](../src/recbole3/dataset/__init__.py)) and a YAML config in `configs/dataset/<name>.yaml`.

### Minimal Example

```python
from dataclasses import dataclass, field
import pandas as pd

from recbole3.dataset import (
    BaseDatasetParser, BaseTaskDataset, DATASET_TABLE, DatasetConfig,
    DatasetSpec, ITEM_ID, LABEL, ParsedData, TIMESTAMP, USER_ID,
)
from recbole3.dataset.cache import DatasetCache


@dataclass(slots=True)
class MyDatasetConfig(DatasetConfig):
    name: str = field(default="my_retrieval")
    source_path: str = field(default="data/raw/my_dataset.csv")
    processed_dir: str = field(default="data/processed/my_retrieval")
    refresh_cache: bool = field(default=False)


class MyDatasetParser(BaseDatasetParser):
    config: MyDatasetConfig

    def parse(self) -> ParsedData:
        cache = DatasetCache(self.config.processed_dir)
        if not self.config.refresh_cache and cache.parsed_exists():
            return cache.read_parsed()

        df = pd.read_csv(self.config.source_path)
        interactions = pd.DataFrame({
            USER_ID: df["reviewer_id"],
            ITEM_ID: df["asin"],
            TIMESTAMP: df["timestamp"],
            LABEL: df["label"],
        })
        item_table = (
            df.loc[:, ["asin", "title"]]
            .drop_duplicates("asin")
            .rename(columns={"asin": ITEM_ID})
        )
        parsed = ParsedData(interactions=interactions, item_table=item_table)
        cache.write_parsed(parsed)
        return parsed


class MyDataset(BaseTaskDataset):
    config_cls = MyDatasetConfig
    parser_cls = MyDatasetParser


DATASET_TABLE["my_retrieval"] = DatasetSpec(
    dataset_cls=MyDataset,
    config_cls=MyDatasetConfig,
)
```

### Dataset Boundaries

- **Parser owns**: download, raw cleanup, `DatasetCache` read/write, raw `interactions` / optional `user_table` / `item_table`.
- **Parser must NOT do**: 0-based ID remapping, train negative sampling, padding, or model-specific features.
- **Contracts**: `interactions` has non-null raw `user_id` and `item_id`; optional entity tables have unique non-null IDs (missing rows are auto-appended during `prepare()`).

---

## 2. Adding a Model

Place all model code in `src/recbole3/model/<name>/` (`config.py`, `data.py`, `model.py`, optional `trainer.py` / `pipeline.py`, `__init__.py`).

### Step 1: Config & Model

- Subclass `ModelConfig` (or `SequentialModelConfig` if you use `history_max_length`).
- Implement `BaseRetrievalModel` or `BaseRankingModel`:
  - `ensure_initialized(prepared_data)` — lazy init using `prepared_data.get_num_items()`.
  - `build_train_collator(prepared_data)` and `build_eval_collator(prepared_data)` returning `BaseCollator` instances (note: collators receive pandas DataFrames from `FrameDataset.__getitems__`).
  - `forward(batch)` and `compute_loss(batch, outputs)`.
  - `predict(...)`:
    - Ranking: `predict(model_inputs) -> Tensor [B]`
    - Retrieval: `predict(model_inputs, *, k, candidate_item_ids, exclude_item_ids, exclude_mask) -> Tensor [B, k]`

### Step 2: Model-Side Dataset (Optional)

If your model needs extra columns beyond `BaseTaskDataset`, subclass `BaseModelDataset` (or `BaseSequentialModelDataset` for prefix `history_item_ids`):

```python
from recbole3.model import BaseSequentialModelDataset


class MyModelDataset(BaseSequentialModelDataset):
    pass  # automatically adds history_item_ids across train -> valid -> test
```

Rules for `BaseModelDataset`:
- Override `_build_model_datasets(self, *, model_config) -> ModelDatasets(...)` (do not override `from_task_dataset`).
- Preserve the source `task`; any split left as `None` keeps the cloned prepared split unchanged.

### Step 3: Custom Trainer or Pipeline (Optional)

- **Custom `Trainer`**: Subclass `Trainer` (and optionally `TrainerConfig`) when your training loop differs (e.g., alternating optimization, multi-stage SL→RL, custom eval batching). Reuse `build_dataloader`, `build_optimizer`, `build_scheduler`, and evaluation utilities where possible.
- **Custom `Pipeline`**: Subclass `Pipeline` when the workflow does not fit standard PyTorch `Trainer` execution (e.g., Hugging Face `Trainer` LoRA SFT, API-based rerankers/agents, multi-stage orchestrators).

### Step 4: Register in `MODEL_TABLE` with `LazyImport`

Always wrap classes that import optional extras (`transformers`, `peft`, `fbgemm-gpu`, `openai`, `vllm`) with `LazyImport` so importing `recbole3.model` never fails in minimal environments:

```python
from recbole3.model import MODEL_TABLE, ModelSpec
from recbole3.utils import LazyImport

MODEL_TABLE["my_model"] = ModelSpec(
    model_cls=LazyImport("recbole3.model.my_model.model", "MyModel"),
    config_cls=MyModelConfig,
    model_data_cls=MyModelDataset,
    trainer_cls=Trainer,
    trainer_config_cls=TrainerConfig,
    pipeline_cls=Pipeline,  # or LazyImport(...)
)
```

### Step 5: Add YAML Config

Create `configs/model/<name>.yaml` with `# @package _global_` defining both `model` and its default `trainer` block:

```yaml
# @package _global_

model:
  name: my_model
  history_max_length: 20

trainer:
  batch_size: 256
  max_epochs: 100
  monitor: ndcg@10
  optimizer:
    name: Adam
    kwargs:
      lr: 0.001
  eval:
    protocol: full
    exclude_history: false
    metrics:
      - name: recall
        ks: [5, 10]
      - name: ndcg
        ks: [5, 10]
```

---

## 3. Testing & Verification

Add unit tests under [`tests/`](../tests/) (e.g., `tests/test_<model>.py`) covering:
- Config validation and `MODEL_TABLE` / `DATASET_TABLE` lookup (verifying lazy imports do not break minimal environments).
- Synthetic small-scale forward pass, loss computation, and `predict()` output shapes / exclusion masking.
- Documentation link and registry consistency (`pytest tests/test_docs_consistency.py`).

Run the test suite with:

```bash
pytest
```

---

## 4. Model Documentation Standard

When adding or updating a model page, place one concise English markdown file under the model's primary paradigm subdirectory in `docs/models/`:

- `docs/models/generative/<model>.md`
- `docs/models/scaling/<model>.md`
- `docs/models/reasoning/<model>.md`
- `docs/models/llm/<model>.md`
- `docs/models/agent/<model>.md`

Keep each model doc concise (~80–150 lines) starting with a paper citation header (`> **Paper**: [*Title*](url) (Author et al., Venue Year)`) followed by this 5-section structure, and register it in [`docs/models/README.md`](models/README.md):

1. **Overview**: Paradigm, paper/core idea, and key implementation notes (plus a brief code layout pointer).
2. **Prerequisites**: Required optional extra, external tools/checkpoints, or upstream artifacts (e.g., `sid_file`, embeddings).
3. **Quick Run**: 2–4 copy-pasteable `python -m recbole3.run ...` (or multi-stage) commands for common setups.
4. **Key Configs**: Concise table of the most important overrides (link to `configs/model/<model>.yaml` instead of duplicating every field).
5. **Notes & Pitfalls**: Practical debugging tips, alignment caveats, and known constraints.

Only add a directory under [`examples/`](../examples/README.md) when a model requires a multi-script workflow or external training frameworks (e.g., LlamaFactory, VeRL, multi-stage shell recipes).

---

## 5. Pre-PR Checklist

- [ ] `dataset.name` / `model.name` in YAML matches `DATASET_TABLE` / `MODEL_TABLE` key exactly.
- [ ] Optional dependencies are guarded with `LazyImport` and declared in [`pyproject.toml`](../pyproject.toml).
- [ ] Framework 0-based item IDs are respected (any padding/offset is strictly model-internal).
- [ ] Unit tests pass (`pytest`).
- [ ] New model is indexed in [`docs/models/README.md`](models/README.md) (and documented under `docs/models/<paradigm>/<model>.md`).
