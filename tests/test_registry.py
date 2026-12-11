from __future__ import annotations

import textwrap

import pytest

from recbole3.config import configs_dir, instantiate_dataclass
from recbole3.dataset import DATASET_TABLE, get_dataset_spec
from recbole3.model import MODEL_TABLE, get_model_spec
from recbole3.run import compose_config
from tests.stubs import run_python_snippet


REGISTERED_DATASETS = tuple(sorted(DATASET_TABLE))
REGISTERED_MODELS = tuple(sorted(MODEL_TABLE))


def test_component_tables_expose_stub_components(stub_tables: None) -> None:
    assert get_dataset_spec("stub_dataset").config_cls.__name__ == "StubDatasetConfig"
    model_spec = get_model_spec("stub_model")
    assert model_spec.config_cls.__name__ == "StubModelConfig"
    assert model_spec.trainer_config_cls.__name__ == "StubTrainerConfig"


def test_registry_rejects_unknown_component_names() -> None:
    with pytest.raises(KeyError, match="Unknown dataset"):
        get_dataset_spec("does_not_exist")
    with pytest.raises(KeyError, match="Unknown model"):
        get_model_spec("does_not_exist")


@pytest.mark.parametrize("dataset_name", REGISTERED_DATASETS)
def test_all_registered_dataset_yamls_compose_and_instantiate(dataset_name: str) -> None:
    yaml_path = configs_dir() / "dataset" / f"{dataset_name}.yaml"
    assert yaml_path.is_file(), f"Missing dataset YAML: {yaml_path}"

    cfg = compose_config(overrides=[f"dataset={dataset_name}"])
    spec = get_dataset_spec(dataset_name)
    dataset_cfg = instantiate_dataclass(spec.config_cls, cfg.dataset)

    assert dataset_cfg.name == dataset_name


@pytest.mark.parametrize("model_name", REGISTERED_MODELS)
def test_all_registered_model_yamls_compose_and_instantiate(model_name: str) -> None:
    yaml_path = configs_dir() / "model" / f"{model_name}.yaml"
    assert yaml_path.is_file(), f"Missing model YAML: {yaml_path}"

    cfg = compose_config(overrides=[f"model={model_name}"])
    spec = get_model_spec(model_name)
    model_cfg = instantiate_dataclass(spec.config_cls, cfg.model)
    assert model_cfg.name == model_name

    if cfg.get("trainer") is not None:
        trainer_cfg = instantiate_dataclass(spec.trainer_config_cls, cfg.trainer)
        assert isinstance(trainer_cfg, spec.trainer_config_cls)


def test_registries_and_core_modules_import_lazily_without_optional_deps_or_cycles() -> None:
    code = textwrap.dedent(
        """
        import builtins
        import importlib
        import sys

        blocked = {
            "transformers",
            "fbgemm_gpu",
            "sentence_transformers",
            "peft",
            "trl",
            "bitsandbytes",
            "vllm",
            "faiss",
            "nltk",
            "openai",
            "datasets",
            "modelscope",
            "k_means_constrained",
            "flash_attn",
        }
        real_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            top = name.split(".", 1)[0]
            if top in blocked:
                raise AssertionError(f"unexpected optional dependency import: {name}")
            return real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded_import

        core_modules = (
            "recbole3.config",
            "recbole3.utils",
            "recbole3.dataset",
            "recbole3.evaluation",
            "recbole3.model",
            "recbole3.trainer_config",
            "recbole3.trainer",
            "recbole3.pipeline",
            "recbole3.logger",
            "recbole3.run",
        )
        for mod_name in core_modules:
            assert importlib.import_module(mod_name) is not None

        from recbole3.dataset import DATASET_TABLE, get_dataset_spec
        from recbole3.model import MODEL_TABLE, get_model_spec

        assert len(DATASET_TABLE) >= 6
        assert len(MODEL_TABLE) >= 22
        for name in DATASET_TABLE:
            assert get_dataset_spec(name).config_cls is not None
        for name in MODEL_TABLE:
            assert get_model_spec(name).config_cls is not None
        for pkg in blocked:
            assert pkg not in sys.modules, f"{pkg} was imported unexpectedly"
        """
    )
    proc = run_python_snippet(code)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
