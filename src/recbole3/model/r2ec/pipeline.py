from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from recbole3.config import RuntimeConfig, instantiate_dataclass
from recbole3.dataset import get_dataset_spec
from recbole3.evaluation.config import EvalConfig
from recbole3.model.r2ec.config import R2ecConfig
from recbole3.model.r2ec.data import native_payload, score_predictions
from recbole3.model.r2ec.utils import selected_metrics
from recbole3.pipeline import Pipeline
from recbole3.utils import require_component_cfg, require_component_name


@dataclass(frozen=True, slots=True)
class _R2ecBenchmarkSpec:
    category: str
    sizes: tuple[int, int, int]
    catalog_sha256: str
    hash_algorithm: str
    python_version: str


_BENCHMARKS: dict[str, _R2ecBenchmarkSpec] = {
    "Musical_Instruments": _R2ecBenchmarkSpec(
        category="Musical_Instruments",
        sizes=(27498, 3437, 3438),
        catalog_sha256="a53d9fd321a5b438ad1841265608011d6aba3fbd53adc3e084c27b1d43efa06e",
        hash_algorithm="siphash24",
        python_version="3.10",
    ),
    "Video_Games": _R2ecBenchmarkSpec(
        category="Video_Games",
        sizes=(50801, 6350, 6351),
        catalog_sha256="80a8e1209853cd3fd0fc0e4b620ea8172c8b5042a6ee7246af98a5c8e2a551ac",
        hash_algorithm="siphash13",
        python_version="3.11",
    ),
}

_BENCHMARK_ALIASES: dict[str, str] = {
    "Musical_Instruments": "Musical_Instruments",
    "Video_Games": "Video_Games",
    "r2ec_instruments": "Musical_Instruments",
    "r2ec_games": "Video_Games",
}


def _resolve_benchmark(category_or_alias: str) -> _R2ecBenchmarkSpec:
    canonical = _BENCHMARK_ALIASES.get(category_or_alias)
    if canonical is None:
        raise ValueError(
            f"Unsupported R²ec category {category_or_alias!r}. Choose one of {tuple(_BENCHMARKS)}."
        )
    return _BENCHMARKS[canonical]


def _matches_catalog(rows: list[dict], category: str) -> bool:
    spec = _resolve_benchmark(category)
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == spec.catalog_sha256


def _order_descriptions(rows: list[dict], category: str) -> None:
    """Replay the source list(set(...)) under the original CPython string hash."""
    multi = [row for row in rows if len(row["description"]) > 1]
    if not multi:
        return
    spec = _resolve_benchmark(category)
    algorithm, version = spec.hash_algorithm, spec.python_version
    if sys.hash_info.algorithm == algorithm:
        command = [sys.executable]
    elif python := shutil.which(f"python{version}"):
        command = [python]
    elif os.name == "nt" and shutil.which("py"):
        command = ["py", f"-{version}"]
    else:
        raise RuntimeError(f"Install CPython {version} for {spec.category} or provide model.description_order.")
    # Only the standard library is required. The hash seed is read at process start.
    code = "import json, sys; json.dump([list(set(x)) for x in json.load(sys.stdin)], sys.stdout)"
    result = subprocess.run(
        [*command, "-S", "-c", code], check=True, stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONHASHSEED": "42", "PYTHONPATH": "", "PYTHONSAFEPATH": "1"},
        input=json.dumps([row["description"] for row in multi]).encode(),
    )
    for row, parts in zip(multi, json.loads(result.stdout), strict=True):
        row["description"] = parts


def report(path: Path, category: str) -> dict:
    """Audit the training log without loading private weights or running inference."""
    state = SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))
    train, valid, test = _resolve_benchmark(category).sizes
    interval = train // (24 * 8)
    if state.eval_steps != interval:
        raise ValueError("Trainer evaluation cadence does not match the dataset.")
    result = selected_metrics(state)
    for split, size in (("valid", valid), ("test", test)):
        scores = result[split]["metrics"]
        for k in (5, 10):
            hits = scores[f"recall@{k}"] * size
            if abs(hits - round(hits)) > 1e-5:
                raise ValueError("Hit count is inconsistent with the full split size.")
        result[split]["num_requests"] = size
    return result


class R2ecPipeline(Pipeline):
    """Prepare, train and evaluate Gemma RecPO on fixed RecBole retrieval requests."""

    def run(self) -> dict[str, Any]:
        runtime = instantiate_dataclass(RuntimeConfig, self.cfg.get("runtime"))
        model = instantiate_dataclass(R2ecConfig, require_component_cfg(self.cfg, "model"))
        dataset_cfg = require_component_cfg(self.cfg, "dataset")
        name = require_component_name(dataset_cfg, "dataset")
        if name != "amazon2023_retrieval":
            raise ValueError(
                f"R²ec requires dataset='amazon2023_retrieval' (e.g. +experiment=amazon2023_ts_games), got {name!r}."
            )
        category = str(dataset_cfg.get("category", "")).strip()
        benchmark = _resolve_benchmark(category)
        output = Path(runtime.output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        result: dict[str, Any] = {"stage": model.stage, "dataset": name, "category": benchmark.category}
        if model.stage == "report":
            result.update(report(Path(model.trainer_state).expanduser(), benchmark.category))
        else:
            spec = get_dataset_spec(name)
            dataset = spec.dataset_cls(instantiate_dataclass(spec.config_cls, dataset_cfg))
            data = dataset.prepare(eval_config=EvalConfig(protocol="full", exclude_history=True))
            payload = native_payload(
                data,
                model.description_order,
                history_max_length=model.history_max_length,
                catalog_key=benchmark.category,
            )
            result["prepared_data"] = self.serialize_prepared_data(data)
        if model.stage == "evaluation":
            metrics = score_predictions(Path(model.predictions).expanduser(), payload)
            result["test"] = {"metrics": metrics, "num_requests": len(payload["test"])}
        elif model.stage in {"prepare", "training"}:
            catalog = payload["item_info"]
            matched = _matches_catalog(catalog, benchmark.category)
            if not matched and not model.description_order:
                _order_descriptions(catalog, benchmark.category)
                matched = _matches_catalog(catalog, benchmark.category)
            result["table_catalog_match"] = matched
            if model.stage == "training" and not result["table_catalog_match"]:
                raise ValueError("Catalog differs from the R²ec benchmark. Verify the source and description order.")
            native_dir = output / "author_data"
            export_dataset(payload, native_dir)
            result["native_dataset"] = str(native_dir)
            if model.stage == "training":
                result.update(run_training(model, runtime.seed, benchmark.category, native_dir, output))
                ranking = selected_ranking(output / "fit", result["selected_step"], model.resume_checkpoint)
                result["ranking_verified"] = ranking.is_file()
                if not result["ranking_verified"] and ranking.parent.parent == output / "fit":
                    raise RuntimeError("The selected R²ec test ranking was not saved.")
                if result["ranking_verified"]:
                    scores = score_predictions(ranking, payload)
                    if any(abs(value - result["test"]["metrics"][key]) > 1e-6 for key, value in scores.items()):
                        raise RuntimeError("RecBole and online RecPO disagree on the selected test ranking.")
                    result["predictions"] = str(ranking)
        summary = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        (output / f"r2ec-{model.stage}.json").write_text(summary + "\n", encoding="utf-8")
        print(summary)
        return result


def export_dataset(payload: dict[str, list[dict]], target: Path) -> None:
    try:
        from datasets import Dataset, DatasetDict
    except ImportError as exc:
        raise ImportError("Install recbole3[huggingface] to export R²ec datasets.") from exc

    # Each run gets its own Arrow files and tokenizer caches.
    target.mkdir(exist_ok=False)
    DatasetDict({split: Dataset.from_list(rows) for split, rows in payload.items()}).save_to_disk(str(target))


def selected_ranking(fit: Path, step: int, resume: str | None) -> Path:
    """A validation winner can predate the current output directory."""
    relative = Path("rankings") / f"test-{step}.jsonl"
    if resume:
        state = Path(resume).expanduser() / "trainer_state.json"
        best = json.loads(state.read_text(encoding="utf-8")).get("best_model_checkpoint")
        if best and Path(best).name == f"checkpoint-{step}":
            return Path(best).parent / relative
    return fit / relative


def _check_checkpoint(folder: Path, *, resuming: bool) -> None:
    """DeepSpeed restores model and optimizer shards even for the validation winner."""
    role = "resume" if resuming else "validation-best"
    latest = folder / "latest"
    if not latest.is_file():
        raise ValueError(f"Incomplete {role} checkpoint: missing {latest}.")
    tag = latest.read_text(encoding="utf-8").strip()
    step = folder.name.removeprefix("checkpoint-")
    if not step.isdecimal() or tag != f"global_step{int(step) * 4}":
        raise ValueError(f"Inconsistent {role} checkpoint and DeepSpeed steps in {folder}.")
    files = ["adapter_model.safetensors", f"{tag}/mp_rank_00_model_states.pt"]
    files.extend(f"{tag}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt" for rank in range(3))
    if resuming:
        files.extend(["adapter_config.json", "scheduler.pt"])
        for rank in range(3):
            files.extend([f"rng_state_{rank}.pth", f"original-item-cache-rank{rank}.safetensors"])
    for file in files:
        path = folder / file
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete {role} checkpoint: missing or empty {path}.")


def check_resume(checkpoint: Path, category: str) -> int:
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    step = state["global_step"]
    previous = checkpoint.parent / "category.txt"
    if previous.exists() and previous.read_text(encoding="utf-8").strip() != category:
        raise ValueError("Cannot resume from a different dataset.")
    if state["eval_steps"] != (143 if category == "Musical_Instruments" else 264):
        raise ValueError("Checkpoint cadence does not match the selected dataset.")
    if checkpoint.name != f"checkpoint-{step}":
        raise ValueError("Checkpoint directory does not match the saved training step.")
    best = state.get("best_model_checkpoint")
    if best and Path(best).resolve() != checkpoint.resolve():
        _check_checkpoint(Path(best), resuming=False)
    _check_checkpoint(checkpoint, resuming=True)
    return step


def run_training(config: R2ecConfig, seed: int, category: str, data: Path, output: Path) -> dict:
    if "LOCAL_RANK" in os.environ:
        raise ValueError("Run R²ec once with python. The pipeline launches Accelerate internally.")
    base = Path(config.base_model).expanduser().resolve()
    deepspeed = Path(__file__).with_name("zero2.yaml")
    signature = json.loads((base / "config.json").read_text(encoding="utf-8"))
    architecture = tuple(signature.get(key) for key in ("model_type", "hidden_size", "num_hidden_layers"))
    if architecture != ("gemma2", 2304, 26):
        raise ValueError("R²ec training requires the Gemma-2-2B-IT base checkpoint.")
    options = {
        "dataset_dir": str(data),
        "dataset_category": category,
        "output_dir": str(output),
        "seed": seed,
        "early_stopping_patience": config.early_stopping_patience,
        "cpu_offload": config.cpu_offload,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
    }
    resume = Path(config.resume_checkpoint).expanduser().resolve() if config.resume_checkpoint else None
    step = check_resume(resume, category) if resume else 0
    if resume:
        options["resume_from_checkpoint"] = str(resume)
    fit = output / "fit"
    fit.mkdir(exist_ok=False)
    (fit / "category.txt").write_text(category + "\n", encoding="utf-8")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--config_file", str(deepspeed), "--num_processes", "3", "--main_process_port", str(port),
        "--module", "recbole3.model.r2ec.worker", str(base),
    ]
    env = os.environ | {
        "VLLM_USE_V1": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "TOKENIZERS_PARALLELISM": "false",
        "PYTHONHASHSEED": str(seed),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    env.setdefault("NCCL_P2P_DISABLE", "1")
    env.setdefault("NCCL_IB_DISABLE", "1")
    checkpoint = fit / "final_checkpoint"
    receipt = fit / f"selected-from-{step}.json"
    (fit / f"recipe-from-{step}.json").write_text(json.dumps(options, indent=2), encoding="utf-8")
    subprocess.run([*command, json.dumps(options)], env=env, check=True)
    if not (checkpoint / "adapter_model.safetensors").is_file() or not receipt.is_file():
        raise RuntimeError("R²ec training returned without a selected adapter or its evaluation.")
    return {"fit": {"checkpoint_path": str(checkpoint)}, **json.loads(receipt.read_text(encoding="utf-8"))}
