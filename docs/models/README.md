# Models

RecBole3.0 currently registers **22 models** in [`MODEL_TABLE`](../../src/recbole3/model/__init__.py), organized into five paradigm subdirectories:

- `generative/` — Generative Recommendation (Semantic ID tokenizers & generative recommenders)
- `scaling/` — Scaling-based Recommendation (Sequential & CTR scaling architectures)
- `reasoning/` — Latent Reasoning Recommendation
- `llm/` — LLM-based Recommendation (Fine-tuned & prompt-based LLMs)
- `agent/` — Agent-based Recommendation

Every model has a YAML config under [`configs/model/`](../../configs/model/) and a dedicated guide following the 5-section template in [`docs/developing.md`](../developing.md#4-model-documentation-standard). Models spanning two paradigms are placed in their primary directory and cross-tagged below.

---

## Generative Recommendation (`generative/`)

| Model | Cross-Paradigm | Extra | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|---|
| `rqvae` | — | `rqvae` | Text encoder (`sent_emb_model`) or `sem_emb_file`; produces `sid_file` | [`rqvae.yaml`](../../configs/model/rqvae.yaml) | [rqvae.md](generative/rqvae.md) |
| `letter` | — | `letter` | Text embeddings + CF embeddings (`tools.generate_letter_cf_hstu`); produces `sid_file` | [`letter.yaml`](../../configs/model/letter.yaml) | [letter.md](generative/letter.md) |
| `tiger` | — | `tiger` | Pre-built `sid_file` (from `rqvae` or `letter`) | [`tiger.yaml`](../../configs/model/tiger.yaml) | [tiger.md](generative/tiger.md) |
| `etegrec` | — | `etegrec` | 3-stage: item embeddings (`tools.generate_etegrec_cf_hstu` or `sent_emb_model`) → RQVAE pretrain → joint training | [`etegrec.yaml`](../../configs/model/etegrec.yaml) | [etegrec.md](generative/etegrec.md) |
| `care` | Latent Reasoning | `care` (`transformers<5`) | Pre-built `sid_file` + Qwen2 `base_model` | [`care.yaml`](../../configs/model/care.yaml) | [care.md](generative/care.md) |
| `lcrec` | LLM-based | `lc-rec` | Pre-built `sid_file` + `model_name_or_path` (custom pipeline) | [`lcrec.yaml`](../../configs/model/lcrec.yaml) | [lcrec.md](generative/lcrec.md) |
| `minionerec` | LLM-based | `minionerec` | Pre-built `sid_file` + `model_name_or_path`; multi-stage `sft` / `grpo` / `evaluation` | [`minionerec.yaml`](../../configs/model/minionerec.yaml) | [minionerec.md](generative/minionerec.md) |
| `rpg` | — | — | `sent_emb_model` + Faiss OPQ/PQ (or pre-built `semantic_id_file`) | [`rpg.yaml`](../../configs/model/rpg.yaml) | [rpg.md](generative/rpg.md) |

## Scaling-based Recommendation (`scaling/`)

| Model | Cross-Paradigm | Extra | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|---|
| `hstu` | — | `hstu` (`fbgemm-gpu`) | Timestamp-enriched retrieval dataset (standard `Pipeline` + `Trainer`) | [`hstu.yaml`](../../configs/model/hstu.yaml) | [hstu.md](scaling/hstu.md) |
| `lsrm` | — | — | Retrieval dataset + `transformers` (`GPT2LMHeadModel`, standard `Pipeline` + `Trainer`) | [`lsrm.yaml`](../../configs/model/lsrm.yaml) | [lsrm.md](scaling/lsrm.md) |
| `rankmixer` | — | — | Ranking dataset (`dataset=avazu_ctr`, `labeled` protocol; custom pipeline) | [`rankmixer.yaml`](../../configs/model/rankmixer.yaml) | [rankmixer.md](scaling/rankmixer.md) |

## Latent Reasoning Recommendation (`reasoning/`)

| Model | Cross-Paradigm | Extra | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|---|
| `rearec` | — | `hstu` (if `backbone=hstu`) | `backbone=sasrec` (no extra) or `backbone=hstu` (timestamps + `fbgemm-gpu`); `erl` / `prl` | [`rearec.yaml`](../../configs/model/rearec.yaml) | [rearec.md](reasoning/rearec.md) |
| `lares` | — | — | Two-stage SL → RL (GRPO) custom trainer | [`lares.yaml`](../../configs/model/lares.yaml) | [lares.md](reasoning/lares.md) |

*(See also [CARE](generative/care.md) under Generative Recommendation.)*

## LLM-based Recommendation (`llm/`)

| Model | Cross-Paradigm | Extra | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|---|
| `bigrec` | — | `bigrec` (+ `vllm`) | Pretrained CausalLM (`llm_path`); LoRA SFT + vLLM beam-search + embedding grounding | [`bigrec.yaml`](../../configs/model/bigrec.yaml) | [bigrec.md](llm/bigrec.md) |
| `e4srec` | — | — | Pretrained CausalLM (`base_model`) + `transformers` / `peft`; single-pass full ranking | [`e4srec.yaml`](../../configs/model/e4srec.yaml) | [e4srec.md](llm/e4srec.md) |
| `llamarec` | — | `llamarec` | Stage-1 retriever (`lrurec`, `auto_stage1=true`) + 4-bit QLoRA LLM ranker (`base_model`) | [`llamarec.yaml`](../../configs/model/llamarec.yaml) | [llamarec.md](llm/llamarec.md) |
| `lrurec` | — | — | Standalone sequential retriever / LlamaRec Stage-1 backbone | [`lrurec.yaml`](../../configs/model/lrurec.yaml) | [lrurec.md](llm/lrurec.md) |
| `llm4rs` | — | — | OpenAI-compatible API endpoint + candidate source (`random` / `bm25` / backbone); `point` / `pair` / `list` | [`llm4rs.yaml`](../../configs/model/llm4rs.yaml) | [llm4rs.md](llm/llm4rs.md) |
| `llmrank` | — | `llmrank` | Inference-only reranker: candidate source (`random` / `bm25` / backbone) + `identity` or `openai` backend | [`llmrank.yaml`](../../configs/model/llmrank.yaml) | [llmrank.md](llm/llmrank.md) |

*(See also [LC-Rec](generative/lcrec.md) and [MiniOneRec](generative/minionerec.md) under Generative Recommendation.)*

## Agent-based Recommendation (`agent/`)

| Model | Cross-Paradigm | Extra | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|---|
| `agentcf` | — | — | OpenAI-compatible API endpoint + `dataset=agentcf` (or compatible retrieval dataset) | [`agentcf.yaml`](../../configs/model/agentcf.yaml) | [agentcf.md](agent/agentcf.md) |
| `agentcfpp` | — | — | OpenAI-compatible API endpoint + `dataset=agentcfpp_cross` (cross-domain) | [`agentcfpp.yaml`](../../configs/model/agentcfpp.yaml) | [agentcfpp.md](agent/agentcfpp.md) |
| `starec` | — | `starec` | `deterministic` smoke backend or OpenAI-compatible endpoint; full training recipe uses LlamaFactory + VeRL + vLLM | [`starec.yaml`](../../configs/model/starec.yaml) | [starec.md](agent/starec.md) |

---

## Quick Launch Pattern

All registered models share the same entry point (see [Getting Started](../getting-started.md) for fair benchmark settings and DDP launches):

```bash
python -m recbole3.run dataset=<dataset_name> model=<model_name> [overrides...]
```
