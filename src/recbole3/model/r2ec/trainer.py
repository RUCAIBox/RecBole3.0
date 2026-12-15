"""RecPO for R²ec, adapted from RRec 449a544 (© 2025 YRY, MIT, see __init__.py)."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from transformers import GenerationConfig, Trainer, TrainingArguments
from transformers.modeling_outputs import CausalLMOutput
from transformers.trainer_utils import seed_worker

from .data import ItemPrompter, UserGenPrompter, UserPrompter
from .utils import Similarity, calculate_metrics, rollout_weights


def _write_rankings(path: Path, dataset, rankings):
    """Keep the per-step predictions in request order for RecBole replay."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        rows = zip(dataset["interaction_id"], dataset["seq_labels"], rankings, strict=True)
        for request, target, (label, items) in rows:
            if target != label:
                raise ValueError("R²ec test predictions and targets are out of order.")
            record = {
                "interaction_id": request,
                "target_item_id": target,
                "top20_item_ids": items,
                "rank": items.index(target) + 1 if target in items else None,
            }
            out.write(json.dumps(record) + "\n")


@dataclass
class RecPOTrainingArguments(TrainingArguments):
    label_names: list[str] = field(default_factory=lambda: ["seq_labels"])
    emb_token: str = "<answer>"
    emb_end_token: str = "</answer>"
    user_input_max_length: int = 2048
    item_input_max_length: int = 768
    generation_config: GenerationConfig | None = None
    mini_batch_size: int = 8
    item_emb_batch_size: int = 64
    dataset_category: str = ""
    dataset_window_size: int = 20
    disable_dropout: bool = True
    similarity_type: str = "dot"
    similarity_temperature: float = 0.02
    similarity_normalization: bool = True
    gather_negs_across_processes: bool = True
    use_vllm: bool = True
    vllm_device: str = "auto"
    vllm_gpu_memory_utilization: float = 0.9
    vllm_dtype: str = "auto"
    epsilon_low: float = 0.2
    epsilon_high: float = 0.28
    advantage_type: Literal["gaussian", "leave-one-out"] = "gaussian"
    reward_ndcg_k: int = 1000
    reward_softmax_weight: float = 0.05
    relabel_topk: int = 1


def _advantages(rewards: torch.Tensor, mode: str) -> torch.Tensor:
    """Compare the sampled profiles for each user independently."""
    group_size = rewards.shape[1]
    mean = rewards.mean(dim=1, keepdim=True)
    if mode == "gaussian":
        if group_size == 1:
            return torch.ones_like(rewards)
        return (rewards - mean) / (rewards.std(dim=1, keepdim=True) + 1e-8)
    if mode == "leave-one-out":
        return rewards * (1 + 1 / group_size) - mean
    raise ValueError(f"Unknown RecPO advantage type {mode!r}.")


def _encode(model, inputs, prefix):
    return model(
        input_ids=inputs[f"{prefix}_input_ids"],
        attention_mask=inputs[f"{prefix}_attention_mask"],
        return_causal_output=False,
        return_with_last_hidden_states=True,
    )


class RecPOTrainer(Trainer):
    """Sample profiles, score them against the catalog and update both encoders."""

    args: RecPOTrainingArguments

    def __init__(self, model, args, data_collator, full_dataset, processing_class=None, **kwargs):
        if not args.use_vllm:
            raise ValueError("R²ec training requires vLLM.")
        args.mini_batch_size = min(args.mini_batch_size, args.per_device_train_batch_size)
        common = dict(
            dset=full_dataset, tokenizer=processing_class, category=args.dataset_category,
            emb_token=args.emb_token, emb_end_token=args.emb_end_token,
        )
        generator = UserGenPrompter(window_size=args.dataset_window_size, **common)
        self.user_prompter = UserPrompter(
            window_size=args.dataset_window_size, input_ids_max_length=args.user_input_max_length, **common
        )
        item_prompter = ItemPrompter(input_ids_max_length=args.item_input_max_length, **common)
        splits = {}
        for split in ("train", "valid", "test"):
            rows = full_dataset[split].rename_columns({"history_item_id": "seq_input_ids", "item_id": "seq_labels"})
            splits[split] = item_prompter.convert_dataset(dset=generator.convert_dataset(dset=rows))
        train = splits["train"].add_column("train_data_id", range(len(splits["train"])))
        self.item_dataset = item_prompter.convert_dataset(dset=full_dataset["item_info"])
        self.item_hs = None
        self.similarity = Similarity(args)
        self._stored_metrics = defaultdict(lambda: defaultdict(list))
        if args.gradient_checkpointing:
            model.enable_input_require_grads()
        if args.disable_dropout:
            from trl.trainer import disable_dropout_in_model

            disable_dropout_in_model(model)
        super().__init__(
            model=model, args=args, data_collator=data_collator, processing_class=processing_class,
            train_dataset=train, eval_dataset={"test": splits["test"], "valid": splits["valid"]}, **kwargs
        )
        if self.accelerator.is_main_process:
            self._init_vllm(model.name_or_path)
        self.accelerator.wait_for_everyone()
        self._move_model_to_vllm()
        self._last_loaded_step = 0

    def _init_vllm(self, model_name):
        from vllm import LLM, SamplingParams

        args = self.args
        device = args.vllm_device
        if device == "auto":
            device = f"cuda:{self.accelerator.num_processes}"
        # vLLM 0.7 runs a single model replica inside rank zero's distributed process.
        with patch("torch.distributed.get_world_size", return_value=1), patch(
            "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling", return_value=None
        ):
            self.llm = LLM(
                model=model_name, tokenizer=args.output_dir, device=device,
                gpu_memory_utilization=args.vllm_gpu_memory_utilization, dtype=args.vllm_dtype,
            )
        config = args.generation_config
        shared = dict(
            max_tokens=config.max_new_tokens, repetition_penalty=config.repetition_penalty,
            stop=[args.emb_token] if args.emb_token else None, include_stop_str_in_output=True,
        )
        self.vllm_sampling_params = SamplingParams(
            temperature=config.temperature, top_k=config.top_k, top_p=config.top_p,
            n=config.num_return_sequences, seed=args.seed, **shared
        )
        self.vllm_no_sampling_params = SamplingParams(temperature=0, **shared)

    def _move_model_to_vllm(self):
        from accelerate.utils.other import is_compiled_module
        from trl.models import unwrap_model_for_generation

        with unwrap_model_for_generation(self.model, self.accelerator, gather_deepspeed3_params=True) as policy:
            if is_compiled_module(policy):
                policy = policy._orig_mod
            weights = rollout_weights(policy)
            if self.accelerator.is_main_process:
                runner = self.llm.llm_engine.model_executor.driver_worker.model_runner
                with torch.no_grad():
                    runner.model.load_weights(weights)

    def _generate(self, prompts, count):
        from vllm import TokensPrompt

        tokens = [TokensPrompt(prompt_token_ids=prompt) for prompt in prompts]
        params = self.vllm_sampling_params if count > 1 else self.vllm_no_sampling_params
        outputs = self.llm.generate(tokens, params, use_tqdm=False)
        profiles = [[sample.text for sample in request.outputs] for request in outputs]
        if len(profiles) != len(tokens) or any(len(group) != count for group in profiles):
            raise RuntimeError("vLLM returned an incomplete group of R²ec user profiles.")
        return profiles

    def get_model_for_eval(self):
        # The worker invokes this only after Trainer has prepared the ZeRO-2 model.
        model = self.accelerator.unwrap_model(self.model)
        model.eval()
        if callable(getattr(self.optimizer, "eval", None)):
            self.optimizer.eval()
        return model

    @torch.no_grad()
    def _generate_item_embeddings(self, model):
        loader = DataLoader(
            self.item_dataset, batch_size=self.args.item_emb_batch_size, collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers, pin_memory=self.args.dataloader_pin_memory,
            prefetch_factor=self.args.dataloader_prefetch_factor, worker_init_fn=seed_worker,
        )
        ids, embeddings = [], []
        for batch in self.accelerator.prepare(loader):
            batch = self._prepare_inputs(batch)
            ids.extend(batch["item_id"])
            embeddings.append(model(
                input_ids=batch["item_input_ids"], attention_mask=batch["item_attention_mask"],
                return_with_last_hidden_states=True, return_causal_output=False,
            ))
        item_ids, vectors = self.accelerator.gather(
            (torch.tensor(ids, device=self.accelerator.device), torch.cat(embeddings))
        )
        # Accelerate can repeat rows to complete the last batch. As in RRec, keep
        # the last occurrence in rank order, with padding (native ID 0) first.
        positions = {item_id: index for index, item_id in enumerate(item_ids.tolist())}
        if sorted(positions) != list(range(len(self.item_dataset))):
            raise RuntimeError("Incomplete R²ec item catalog.")
        self.item_hs = vectors[[positions[i] for i in range(len(self.item_dataset))]]

    def _gather_and_cat(self, tensor):
        """Put local rows first, keeping their gradients and detaching remote negatives."""
        ranks = self.accelerator.gather_for_metrics([tensor.detach()], use_gather_object=True)
        if len(ranks) != self.accelerator.num_processes:
            raise RuntimeError("Missing rank in R²ec negative sampling.")
        remote = [value.to(tensor.device) for i, value in enumerate(ranks) if i != self.accelerator.process_index]
        return torch.cat([tensor, *remote])

    def _generate_in_train(self, model, batch):
        if self.state.global_step != self._last_loaded_step:
            self._move_model_to_vllm()
            self._last_loaded_step = self.state.global_step

        prompts = self.accelerator.gather_for_metrics([batch["user_gen_input_ids_no_pad"]], use_gather_object=True)
        results = []
        if self.accelerator.is_main_process:
            flat = [prompt for rank in prompts for prompt in rank]
            results = self._generate(flat, self.args.generation_config.num_return_sequences)
        results = self.accelerator.gather_for_metrics([results], use_gather_object=True)[0]
        size = len(batch["train_data_id"])
        if len(results) != size * self.accelerator.num_processes:
            raise RuntimeError("Missing rank in R²ec profile generation.")
        lengths = [len(self.processing_class.encode(text, add_special_tokens=False)) for row in results for text in row]
        self.store_metrics({"output_len": sum(lengths) / len(lengths)})

        offset = size * self.accelerator.process_index
        examples = []
        for index, profiles in zip(batch["train_data_id"], results[offset:offset + size], strict=True):
            row = self.train_dataset[index] | {"profile": profiles}
            chat = self.user_prompter.to_chat_example(row)
            examples.append(self.user_prompter.totensor_multiple(chat))
        return self._prepare_inputs(self.data_collator(examples))

    def _update_eval_set(self, model, eval_dataset):
        ids = eval_dataset["interaction_id"]
        profiles = {}
        if self.accelerator.is_main_process:
            groups = self._generate(eval_dataset["user_gen_input_ids"], 1)
            profiles = {key: group[0] for key, group in zip(ids, groups, strict=True)}
        profiles = self.accelerator.gather_for_metrics([profiles], use_gather_object=True)[0]
        if len(profiles) != len(eval_dataset):
            raise RuntimeError("Expected one generated profile per R²ec evaluation request.")
        if "profile" in eval_dataset.column_names:
            eval_dataset = eval_dataset.remove_columns("profile")
        return eval_dataset.add_column("profile", [profiles[key] for key in ids])

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # Trainer calls evaluate recursively for each split. Refresh only once per step.
        if eval_dataset is None:
            if self._last_loaded_step != self.state.global_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step
            model = self.get_model_for_eval()
            self._generate_item_embeddings(model)
            for name, dataset in self.eval_dataset.items():
                rows = self._update_eval_set(model, dataset)
                if self.accelerator.is_main_process:
                    cache = Path(self.args.output_dir) / "datasets" / f"reasoning_{name}_{self.state.global_step}"
                    rows.save_to_disk(str(cache))
                rows = self.user_prompter.convert_dataset(dset=rows)
                self.eval_dataset[name] = rows
                length = sum(map(len, rows["user_input_ids"])) / len(rows)
                self.store_metrics({"output_length": length}, metric_key_prefix=f"{metric_key_prefix}_{name}")
        evaluate = super().evaluate
        if metric_key_prefix != "eval_test" or not self.accelerator.is_main_process:
            return evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        # Trainer passes gathered, unpadded batches to compute_metrics. Capture
        # those same scores without another generation or distributed collect.
        compute = self.compute_metrics
        rankings = []

        def capture(prediction, compute_result=False):
            targets = prediction.label_ids.reshape(-1).tolist()
            items = prediction.predictions.topk(20, dim=-1).indices.tolist()
            rankings.extend(zip(targets, items, strict=True))
            return compute(prediction, compute_result=compute_result)

        self.compute_metrics = capture
        try:
            metrics = evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        finally:
            self.compute_metrics = compute
        path = Path(self.args.output_dir) / "rankings" / f"test-{self.state.global_step}.jsonl"
        _write_rankings(path, self.eval_dataset["test"], rankings)
        return metrics

    def _efficient_forward(self, model, batch, prefix, return_with_last_hidden_states=False):
        from trl.trainer.utils import selective_log_softmax

        # RRec trims right padding and one final token before extracting the user vector.
        mask = batch[f"{prefix}_attention_mask"]
        end = int(mask.sum(dim=1).max()) - 1
        ids = batch[f"{prefix}_input_ids"][:, :end]
        labels = batch[f"{prefix}_labels"][:, :end] != -100
        active = labels.nonzero(as_tuple=True)[1]
        width = end - int(active.min()) if active.numel() else end
        # Keep the preceding logit for the first supervised token, then shift targets by one.
        outputs = model(
            ids, attention_mask=mask[:, :end], use_cache=False, return_dict=True,
            return_with_last_hidden_states=return_with_last_hidden_states, logits_to_keep=width + 1,
        )
        if return_with_last_hidden_states:
            outputs, user_h = outputs
        logits = outputs.logits[:, :-1, :][:, -width:]
        logps = selective_log_softmax(logits, ids[:, 1:][:, -width:])
        loss_mask = labels[:, 1:][:, -width:]
        if return_with_last_hidden_states:
            return logps, loss_mask, user_h
        return logps, loss_mask

    def store_metrics(self, metrics, metric_key_prefix="train"):
        for key, value in metrics.items():
            self._stored_metrics[metric_key_prefix][key].append(value)

    def log(self, logs, *args, **kwargs):
        for prefix, values in self._stored_metrics.items():
            by_rank = self.accelerator.gather_for_metrics([values], use_gather_object=True)
            for key in values:
                name = key if prefix == "train" else f"{prefix}_{key}"
                logs[name] = torch.tensor([rank[key] for rank in by_rank]).mean().item()
        self._stored_metrics.clear()
        return super().log(logs, *args, **kwargs)

    def compute_rec_score(self, model, inputs, similarity=None, train_eval="train"):
        training = train_eval == "train"
        samples = self.args.generation_config.num_return_sequences if training else 1
        batch_size = inputs["seq_labels"].shape[0]
        labels = inputs["seq_labels"].reshape(batch_size, 1, 1).expand(-1, samples, -1)
        histories = inputs["seq_input_ids"].repeat_interleave(samples, dim=0)
        if similarity is None:
            similarity, _ = self.compute_sim_val(
                model, inputs | {"seq_input_ids": histories},
                user_input_prefix="multi_user" if training else "user",
            )
        scores = similarity.reshape(batch_size, samples, -1).float()
        cutoff = self.args.reward_ndcg_k
        dcg, _ = calculate_metrics(scores, labels, cutoff)
        ndcg = dcg.sum(dim=-1)
        probability = scores.softmax(dim=-1).gather(-1, labels).squeeze(-1)
        weight = self.args.reward_softmax_weight
        rewards = (1 - weight) * ndcg + weight * probability
        advantages = _advantages(rewards, self.args.advantage_type)
        topk = min(self.args.relabel_topk, samples)
        best = advantages.topk(topk, dim=-1).indices
        relabel = torch.zeros_like(advantages, dtype=torch.bool).scatter_(-1, best, True)

        self.store_metrics(
            {
                "softmax": probability.mean().item(),
                f"ndcg@{cutoff}": ndcg.mean().item(),
                "reward": rewards.mean().item(),
                "advantage": advantages.mean().item(),
            },
            metric_key_prefix=train_eval,
        )
        return {
            "advantages": advantages.flatten(),
            "relabel_mask": relabel.flatten(),
            "seq_input_ids": histories,
            "in_batch_labels": torch.arange(batch_size, device=histories.device).repeat_interleave(samples),
        }

    @staticmethod
    def _rec_mini_batch_iterator(inputs, macro_batch_size, mini_batch_size):
        # All positive items remain available as negatives for every slice of profiles.
        shared = {key: inputs[key] for key in ("seq_labels", "item_input_ids", "item_attention_mask")}
        keys = (
            "multi_user_input_ids", "multi_user_attention_mask", "multi_user_labels",
            "seq_input_ids", "advantages", "in_batch_labels", "relabel_mask",
        )
        for start in range(0, macro_batch_size, mini_batch_size):
            yield shared | {key: inputs[key][start:start + mini_batch_size] for key in keys}

    def training_step(self, model, inputs, *args, **kwargs):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            policy = self.get_model_for_eval()
            inputs.update(self._generate_in_train(policy, inputs))
            inputs.update(self.compute_rec_score(policy, inputs))

        model.train()
        if callable(getattr(self.optimizer, "train", None)):
            self.optimizer.train()
        size = inputs["multi_user_input_ids"].shape[0]
        losses = []
        for batch in self._rec_mini_batch_iterator(inputs, size, self.args.mini_batch_size):
            loss = self.batch_forward(model, batch, prefix="multi_user")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite RecPO minibatch loss.")
            # Each slice triggers one DeepSpeed update. Only the logged value is averaged.
            self.accelerator.backward(loss)
            losses.append(loss.detach())
        return torch.stack(losses).mean()

    def _clipped_loss(self, ratio, advantages):
        # Preserve RRec's broadcast: [B, 1, 1] advantages against all [B, T]
        # token ratios (or [B, 1] target probabilities) before reduction.
        weights = advantages[:, None, None]
        clipped = ratio.clamp(1 - self.args.epsilon_low, 1 + self.args.epsilon_high)
        return -torch.minimum(ratio * weights, clipped * weights)

    def batch_forward(self, model, batch, prefix):
        logps, mask, user_h = self._efficient_forward(
            model, batch, prefix, return_with_last_hidden_states=True,
        )
        advantages = batch["advantages"]
        token_loss = self._clipped_loss((logps - logps.detach()).exp(), advantages)
        token_loss = (token_loss * mask).sum() / mask.sum() / advantages.shape[0]

        similarity, _ = self.compute_sim_train(model, batch, user_input_prefix=prefix, user_h=user_h)
        labels = batch["in_batch_labels"]
        relabel = batch["relabel_mask"]
        processes = self.accelerator.num_processes
        if self.args.gather_negs_across_processes and processes > 1:
            # Each rank contributes the same profile slice and a full block of items.
            items = batch["item_input_ids"].shape[0]
            labels = torch.cat([labels + i * items for i in range(processes)])
            advantages = self._gather_and_cat(advantages)
            relabel = self._gather_and_cat(relabel)
        probs = similarity.softmax(dim=-1).gather(-1, labels[:, None])
        item_loss = self._clipped_loss(probs / probs.detach(), advantages * relabel.float())
        return item_loss.sum(dim=-1).mean() + token_loss

    def compute_sim_train(
        self, model, inputs, user_input_prefix="user", item_input_prefix="item", user_h=None, item_h=None,
    ):
        """Score in-batch negatives and refresh the sampled catalog entries."""
        if user_h is None:
            user_h = _encode(model, inputs, user_input_prefix)
        if item_h is None:
            item_h = _encode(model, inputs, item_input_prefix)
        item_ids = inputs["seq_labels"]
        if self.args.gather_negs_across_processes and self.accelerator.num_processes > 1:
            item_h = self._gather_and_cat(item_h)
            user_h = self._gather_and_cat(user_h)
            item_ids = self._gather_and_cat(item_ids)
        self.item_hs[item_ids] = item_h.detach().to(self.item_hs.dtype)
        return self.similarity(user_h, item_h), torch.arange(user_h.shape[0], device=user_h.device)

    def compute_sim_val(self, model, inputs, user_input_prefix="user", user_h=None, item_h=None):
        """Rank against the catalog with the user's history excluded."""
        if item_h is None:
            if self.item_hs is None:
                self._generate_item_embeddings(model)
            item_h = self.item_hs
        if user_h is None:
            user_h = _encode(model, inputs, user_input_prefix)
        similarity = self.similarity(user_h, item_h)
        histories = inputs["seq_input_ids"]
        if histories.shape[0] != similarity.shape[0]:
            raise ValueError("Each R²ec profile needs one interaction history.")
        # The longest prefix has no right padding. Exclude the sentinel on every row.
        similarity[:, 0] = torch.finfo(similarity.dtype).min
        similarity.scatter_(1, histories, torch.finfo(similarity.dtype).min)
        return similarity, inputs.get("seq_labels")

    def compute_loss(self, model, inputs, return_outputs=False, **loss_kwargs):
        """Trainer evaluation uses ranking metrics. Training calls batch_forward directly."""
        if model.training:
            raise RuntimeError("Use RecPOTrainer.training_step for training.")
        similarity, _ = self.compute_sim_val(model, inputs)
        loss = torch.zeros((), device=similarity.device)
        if not return_outputs:
            return loss
        self.compute_rec_score(model, inputs, similarity=similarity, train_eval="eval")
        return loss, CausalLMOutput(logits=similarity)
