# Models

RecBole3.0 registers its models in [`MODEL_TABLE`](../../src/recbole3/model/__init__.py), organized into five paradigm subdirectories:

- `generative/` — Generative Recommendation (Semantic ID tokenizers & generative recommenders)
- `scaling/` — Scaling-based Recommendation (Sequential & CTR scaling architectures)
- `reasoning/` — Latent Reasoning Recommendation
- `llm/` — LLM-based Recommendation (Fine-tuned & prompt-based LLMs)
- `agent/` — Agent-based Recommendation

Every model has a YAML config under [`configs/model/`](../../configs/model/) and a dedicated guide following the 5-section template in [`docs/developing.md`](../developing.md#4-model-documentation-standard). Models spanning two paradigms are placed in their primary directory and cross-referenced in the related section below.

---

## Generative Recommendation (`generative/`)

| Model | Dependencies | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|
| `rqvae` | `.[rqvae]` *(if encoding text)* | Text encoder (`sent_emb_model`) or precomputed `sem_emb_file`; produces `sid_file` | [`rqvae.yaml`](../../configs/model/rqvae.yaml) | [rqvae.md](generative/rqvae.md) |
| `letter` | `.[letter]` *(+ `.[hstu]` for CF)* | Text embeddings + CF embeddings (`tools.generate_letter_cf_hstu`); produces `sid_file` | [`letter.yaml`](../../configs/model/letter.yaml) | [letter.md](generative/letter.md) |
| `tiger` | `.[tiger]` | Pre-built `sid_file` (from `rqvae` or `letter`) | [`tiger.yaml`](../../configs/model/tiger.yaml) | [tiger.md](generative/tiger.md) |
| `etegrec` | `.[etegrec]` *(+ `.[hstu]` / `sentence-transformers`)* | 3-stage: item embeddings (`tools.generate_etegrec_cf_hstu` or `sent_emb_model`, optional PCA/whitening) → RQ-VAE pretrain → joint training (KL alignment + MLP adapters) | [`etegrec.yaml`](../../configs/model/etegrec.yaml) | [etegrec.md](generative/etegrec.md) |
| `care` | `.[care]` (`transformers<5`) | Pre-built `sid_file` + Qwen2/Qwen2.5 `base_model` (`backbone=qwen2`) or T5 encoder-decoder (`backbone=tiger`) | [`care.yaml`](../../configs/model/care.yaml) | [care.md](generative/care.md) |
| `lcrec` | `.[lc-rec]`, `transformers` | Pre-built `sid_file` + `model_name_or_path` (multi-task LoRA SFT pipeline) | [`lcrec.yaml`](../../configs/model/lcrec.yaml) | [lcrec.md](generative/lcrec.md) |
| `minionerec` | `.[minionerec]` | Pre-built `sid_file` + `model_name_or_path`; multi-stage `sft` / `grpo` / `evaluation` | [`minionerec.yaml`](../../configs/model/minionerec.yaml) | [minionerec.md](generative/minionerec.md) |
| `rpg` | `transformers` *(+ `faiss`, `sentence-transformers`)* | Pre-built `semantic_id_file` or auto-generated OPQ/PQ Semantic IDs | [`rpg.yaml`](../../configs/model/rpg.yaml) | [rpg.md](generative/rpg.md) |

## Scaling-based Recommendation (`scaling/`)

| Model | Dependencies | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|
| `hstu` | `.[hstu]` (`fbgemm-gpu`) | Timestamp-enriched retrieval dataset (standard `Pipeline` + `Trainer`) | [`hstu.yaml`](../../configs/model/hstu.yaml) | [hstu.md](scaling/hstu.md) |
| `lsrm` | `transformers` | Retrieval dataset (`GPT2LMHeadModel`, standard `Pipeline` + `Trainer`) | [`lsrm.yaml`](../../configs/model/lsrm.yaml) | [lsrm.md](scaling/lsrm.md) |
| `rankmixer` | Core only | Ranking dataset (`dataset=avazu_ctr`, `labeled` protocol; custom pipeline) | [`rankmixer.yaml`](../../configs/model/rankmixer.yaml) | [rankmixer.md](scaling/rankmixer.md) |

## Latent Reasoning Recommendation (`reasoning/`)

| Model | Dependencies | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|
| `rearec` | Core only *(or `.[hstu]` if `backbone=hstu`)* | `backbone=sasrec` or `backbone=hstu` (timestamps + `fbgemm-gpu`); `erl` / `prl` | [`rearec.yaml`](../../configs/model/rearec.yaml) | [rearec.md](reasoning/rearec.md) |
| `mancar` | PyTorch ≥ 2.4 | Training-only Swing neighborhoods and fixed-step latent reasoning | [`mancar.yaml`](../../configs/model/mancar.yaml) | [mancar.md](reasoning/mancar.md) |
| `lares` | Core only | Two-stage SL → RL (GRPO) custom trainer with test-time recurrence scaling | [`lares.yaml`](../../configs/model/lares.yaml) | [lares.md](reasoning/lares.md) |

*(See also [CARE](generative/care.md) under Generative Recommendation.)*

## LLM-based Recommendation (`llm/`)

| Model | Dependencies | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|
| `bigrec` | `.[bigrec]` *(+ `vllm` for offline eval)* | Pretrained CausalLM (`llm_path`); LoRA SFT + vLLM beam-search + embedding grounding | [`bigrec.yaml`](../../configs/model/bigrec.yaml) | [bigrec.md](llm/bigrec.md) |
| `e4srec` | `transformers`, `peft` *(+ `bitsandbytes` optional)* | Pretrained CausalLM (`base_model`) + LoRA adapter; single-pass full ranking | [`e4srec.yaml`](../../configs/model/e4srec.yaml) | [e4srec.md](llm/e4srec.md) |
| `llamarec` | `.[llamarec]` | Stage-1 retriever (`lrurec`, `auto_stage1=true`) + 4-bit QLoRA LLM ranker (`base_model`) | [`llamarec.yaml`](../../configs/model/llamarec.yaml) | [llamarec.md](llm/llamarec.md) |
| `lrurec` | Core only | Standalone sequential retriever / LlamaRec Stage-1 backbone | [`lrurec.yaml`](../../configs/model/lrurec.yaml) | [lrurec.md](llm/lrurec.md) |
| `llm4rs` | Core only *(stdlib HTTP client)* | OpenAI-compatible API endpoint (`backend=openai`, or `identity` smoke) + candidate source (`random` / `bm25` / backbone); `point` / `pair` / `list` | [`llm4rs.yaml`](../../configs/model/llm4rs.yaml) | [llm4rs.md](llm/llm4rs.md) |
| `r2ec` | `.[r2ec]` | Gemma-2-2B-IT RecPO or offline ranking evaluation | [`r2ec.yaml`](../../configs/model/r2ec.yaml) | [r2ec.md](llm/r2ec.md) |
| `llmrank` | `.[llmrank]` | Inference-only reranker: candidate source (`random` / `bm25` / backbone) + `openai` (default) or `identity` backend | [`llmrank.yaml`](../../configs/model/llmrank.yaml) | [llmrank.md](llm/llmrank.md) |

*(See also [LC-Rec](generative/lcrec.md) and [MiniOneRec](generative/minionerec.md) under Generative Recommendation.)*

## Agent-based Recommendation (`agent/`)

| Model | Dependencies | Prerequisites / Workflow | Config | Guide |
|---|---|---|---|---|
| `agentcf` | Core only *(stdlib HTTP client)* | OpenAI-compatible API endpoint + `dataset=agentcf` (or compatible retrieval dataset) | [`agentcf.yaml`](../../configs/model/agentcf.yaml) | [agentcf.md](agent/agentcf.md) |
| `agentcfpp` | Core only *(+ `.[huggingface]` for `amazon2023`)* | OpenAI-compatible API endpoint + `dataset=agentcfpp_cross` (cross-domain) | [`agentcfpp.yaml`](../../configs/model/agentcfpp.yaml) | [agentcfpp.md](agent/agentcfpp.md) |
| `starec` | `.[starec]` | Default `backend=openai` (`deterministic` for smoke); full recipe uses LlamaFactory + VeRL + vLLM | [`starec.yaml`](../../configs/model/starec.yaml) | [starec.md](agent/starec.md) |

---

## Quick Launch Pattern

All registered models share the same entry point (see [Getting Started](../getting-started.md) for fair benchmark settings and DDP launches):

```bash
python -m recbole3.run dataset=<dataset_name> model=<model_name> [overrides...]
```
