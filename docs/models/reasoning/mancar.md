# ManCAR

> **Paper**: [*ManCAR: Manifold-Constrained Latent Reasoning with Adaptive Test-Time Computation for Sequential Recommendation*](https://arxiv.org/abs/2602.20093) (Yang et al., KDD 2026)

## Overview

ManCAR retrieves the next item by refining a user's latent representation.

- **Prompt.** Swing retrieves related items for the most recent interactions.
- **Reasoning.** A Transformer encodes the prompt and history together. Each
  subsequent step rescales the last state to the item embedding norm and
  appends a latent token with its own position embedding.
- **Training.** Progressive cross-entropy supervises the target at every step.
  A rank-weighted KL loss also uses the last trigger's Swing neighbors.
- **Inference.** The final state scores the entire catalog. This integration
  uses the fixed-step path from the [reference implementation](https://github.com/FuCongResearchSquad/ManCAR/tree/0a259aa1988892b3edd938437671e6b90190a423).

[Model code](../../../src/recbole3/model/mancar/) includes the Swing builder
and collator in `data.py`, reasoning in `layers.py`, and loss and retrieval in
`model.py`. The standard RecBole trainer handles validation and checkpointing.

## Prerequisites

Use PyTorch 2.4 or newer for `torch.nn.RMSNorm`. The model uses item IDs
only. No text encoder, pretrained weights or offline graph files are needed.
Install the dataset's download extra if the raw data is unavailable locally.

## Quick Run

Run the default model on Amazon Reviews 2023 Musical Instruments.

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval dataset.category=Musical_Instruments \
  dataset.metadata_mode=none model=mancar \
  runtime.output_dir=outputs/mancar_music
```

Try a shorter history with a single reasoning step. The two examples below
show category-specific overrides for the same leave-one-out pipeline.

```bash
python -m recbole3.run \
  dataset=amazon2023_retrieval dataset.category=Musical_Instruments \
  dataset.metadata_mode=none model=mancar model.history_max_length=20 \
  model.reference_mode=true model.reason_step=1 model.items_per_trigger=3 model.pl_weight=2.0 \
  trainer.optimizer.kwargs.lr=0.0002 runtime.seed=0 \
  runtime.output_dir=outputs/mancar_music_single

python -m recbole3.run \
  dataset=amazon2023_retrieval dataset.category=Industrial_and_Scientific \
  dataset.metadata_mode=none model=mancar model.history_max_length=20 \
  model.reference_mode=true model.reason_step=1 model.num_layers=1 model.inner_size=1024 \
  model.pl_weight=0.75 trainer.optimizer.kwargs.lr=0.00075 runtime.seed=0 \
  runtime.output_dir=outputs/mancar_scientific
```

With the R²ec datasets installed, use the same settings for Instruments
and Games. Both time splits supply explicit histories for seen-item filtering.

```bash
for domain in instruments games; do
  python -m recbole3.run \
    dataset=r2ec_${domain} model=mancar \
    model.reference_mode=true model.reason_step=1 model.items_per_trigger=3 \
    trainer.eval.exclude_history=true runtime.seed=0 \
    runtime.output_dir=outputs/mancar_${domain}
done
```

All four single-step runs use batch size 512 and select the best validation
NDCG@10 with patience 5. They explicitly select the reference behavior
used for the original benchmarks. In that mode the source adds a boolean
padding bias to the attention logits, shifts the history mask at each step,
feeds each cached layer the same latent token and retains padded neighbor slots
in the rank prior. The default masks padding, propagates layer outputs and
normalizes the prior over real IDs. Keep this choice fixed for training and evaluation.

## Key Configs

See [mancar.yaml](../../../configs/model/mancar.yaml) for all defaults.

| Key | Default | Effect |
|---|---:|---|
| `model.history_max_length` | 50 | Most recent history items retained |
| `model.trigger_num` | 4 | Recent items used to query Swing |
| `model.items_per_trigger` | 7 | Number of prompt slots per trigger |
| `model.reason_step` | 5 | Additional latent steps after encoding the prefix |
| `model.temperature` | 1.0 | Base temperature for progressive cross-entropy |
| `model.pl_weight` | 1.0 | Progressive loss weight |
| `model.reference_mode` | false | Match the original fixed-step attention and rank prior |
| `model.graph_seed` | 0 | Seed for sampling common users in Swing |
| `trainer.eval.exclude_history` | false | Exclude seen items from full-catalog scoring |

## Notes & Pitfalls

- Swing uses the longest training prefix per user, before model truncation.
  Graph construction can be costly for long histories. `model.reference_mode`
  controls model behavior only. Swing is rebuilt from the current training data.
- Histories use 50 slots internally even with a shorter input cap. Item ID
  zero is reserved for padding inside the model. Predictions use RecBole IDs.
- The model supports `trainer.eval.protocol=full`. Keep the split and seen-item
  policy fixed when comparing models.
- Setting `model.reason_step=0` keeps Swing prompts but skips latent updates.
  Adaptive stopping at inference is outside the scope of this implementation.
