# Examples

This directory contains runnable shell recipes for models that require **multi-stage pipelines** or **external training frameworks** (such as standalone tokenizer pretraining, LlamaFactory, VeRL, or vLLM serving).

Single-command models are documented directly under [`docs/models/`](../docs/models/README.md) and launched via `python -m recbole3.run dataset=... model=...`.

| Recipe | Paradigm | Scope | Model Guide |
|---|---|---|---|
| [`starec/`](starec/README.md) | Agent-based | 6-step STARec pipeline: user split → teacher rollout trace → SFT/RL export → LlamaFactory SFT → VeRL GRPO RL → vLLM evaluation | [`docs/models/agent/starec.md`](../docs/models/agent/starec.md) |
