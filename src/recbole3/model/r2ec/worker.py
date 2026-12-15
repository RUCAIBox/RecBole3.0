"""Accelerate entry point for the two Gemma RecPO runs (RRec, MIT, see __init__.py)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .utils import selected_metrics


def _stale_evaluations(history):
    """Count consecutive validations without a strict NDCG@10 improvement."""
    best, count = float("-inf"), 0
    for entry in history:
        score = entry.get("eval_valid_ndcg@10")
        if score is not None:
            if score > best:
                best, count = score, 0
            else:
                count += 1
    return count


def training_arguments(options, train_size, generation_config):
    from .trainer import RecPOTrainingArguments

    interval = train_size // (24 * 8)
    return RecPOTrainingArguments(
        output_dir=str(Path(options["output_dir"]) / "fit"),
        dataset_category=options["dataset_category"], seed=options["seed"],
        num_train_epochs=options["num_train_epochs"], learning_rate=options["learning_rate"],
        per_device_train_batch_size=8, gradient_accumulation_steps=1, max_grad_norm=1.0,
        per_device_eval_batch_size=32, item_emb_batch_size=128, dataset_window_size=20,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True, bf16_full_eval=True, ddp_find_unused_parameters=False,
        save_strategy="steps", save_steps=interval, save_only_model=False, save_total_limit=5,
        eval_strategy="steps", eval_steps=interval, eval_on_start=False, batch_eval_metrics=True,
        load_best_model_at_end=True, metric_for_best_model="eval_valid_ndcg@10",
        optim="paged_adamw_8bit", lr_scheduler_type="constant_with_warmup", warmup_steps=32,
        report_to="none", logging_steps=1, remove_unused_columns=False, run_name="fit",
        generation_config=generation_config,
        gather_negs_across_processes=True, epsilon_low=0.2, epsilon_high=0.2, relabel_topk=1,
        reward_ndcg_k=1000, reward_softmax_weight=0.05, vllm_gpu_memory_utilization=0.95,
    )


def train(base, options):
    import datasets
    import torch
    from accelerate import Accelerator
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer, EarlyStoppingCallback, GenerationConfig, TrainerCallback, set_seed

    from .data import RRecDataCollator
    from .memory import install_memory_support
    from .model import R2ecModel
    from .trainer import RecPOTrainer
    from .utils import RankingMetrics

    if int(os.environ["WORLD_SIZE"]) != 3 or torch.cuda.device_count() != 4:
        raise RuntimeError("Expose three training GPUs followed by one vLLM GPU.")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    accelerator = Accelerator()
    # Initialize LoRA identically on every rank before Trainer takes over.
    set_seed(options["seed"])
    resume = options.get("resume_from_checkpoint")

    early_stop = EarlyStoppingCallback(early_stopping_patience=options["early_stopping_patience"])

    class CatalogCallback(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_train_begin(self, args, state, control, **kwargs):
            if not resume:
                return
            if Path(resume).name != f"checkpoint-{state.global_step}":
                raise RuntimeError("RecPO did not restore the requested training step.")
            early_stop.early_stopping_patience_counter = _stale_evaluations(state.log_history)
            cache = Path(resume) / f"original-item-cache-rank{args.process_index}.safetensors"
            self.trainer.item_hs = load_file(str(cache))["item_hs"].to(args.device)
            items = self.trainer.item_hs
            if items.shape != (len(self.trainer.item_dataset), 2304) or not torch.isfinite(items).all():
                raise RuntimeError("Restored R²ec item cache is incomplete or invalid.")

        def on_save(self, args, state, control, **kwargs):
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            self.trainer.accelerator.wait_for_everyone()
            name = folder / f"original-item-cache-rank{args.process_index}.safetensors"
            temp = name.with_suffix(".partial")
            save_file({"item_hs": self.trainer.item_hs.detach().cpu().contiguous()}, str(temp))
            temp.replace(name)
            self.trainer.accelerator.wait_for_everyone()

    dataset = datasets.load_from_disk(options["dataset_dir"])
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, padding_side="right")
    tokenizer.generation_prompt = "<start_of_turn>model\n"
    tokenizer.generation_end = "<end_of_turn>"
    generation = GenerationConfig.from_pretrained(base)
    generation.update(
        do_sample=True, max_new_tokens=512, num_return_sequences=4, top_k=200, top_p=1.0, temperature=1.5,
    )
    config = R2ecModel.config_class.from_pretrained(base)
    config.use_cache = False
    config.cache_implementation = None
    config.pad_token_id = tokenizer.pad_token_id
    model = R2ecModel.from_pretrained(
        base, config=config, torch_dtype=torch.bfloat16, device_map={"": accelerator.process_index},
    )
    adapter = LoraConfig(
        task_type="CAUSAL_LM", r=4, lora_alpha=128, lora_dropout=0.05, bias="none",
        target_modules=["k_proj", "v_proj", "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, adapter)
    args = training_arguments(options, len(dataset["train"]), generation)
    if accelerator.is_main_process:
        tokenizer.save_pretrained(args.output_dir)
    accelerator.wait_for_everyone()
    trainer = RecPOTrainer(
        model=model, args=args, processing_class=tokenizer, full_dataset=dataset,
        data_collator=RRecDataCollator(tokenizer=tokenizer, return_tensors="pt"),
        compute_metrics=RankingMetrics(),
        callbacks=[early_stop],
    )
    if options["cpu_offload"]:
        install_memory_support(trainer)
    trainer.add_callback(CatalogCallback(trainer))
    trainer.train(resume_from_checkpoint=resume)
    fit = Path(args.output_dir)
    trainer.save_model(str(fit / "final_checkpoint"))
    if trainer.is_world_process_zero():
        start = int(Path(resume).name.split("-")[-1]) if resume else 0
        receipt = fit / f"selected-from-{start}.json"
        receipt.write_text(json.dumps(selected_metrics(trainer.state)), encoding="utf-8")


if __name__ == "__main__":
    train(sys.argv[1], json.loads(sys.argv[2]))
