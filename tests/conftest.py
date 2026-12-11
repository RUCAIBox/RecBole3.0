from __future__ import annotations

import os
import sys
from typing import Iterator

import pytest


@pytest.fixture(autouse=True)
def _isolate_global_test_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Prevent cross-test contamination of registries, distributed env vars, and AcceleratorState."""
    orig_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("ACCELERATE_TORCH_DEVICE", raising=False)

    dataset_mod = sys.modules.get("recbole3.dataset")
    model_mod = sys.modules.get("recbole3.model")
    orig_datasets = dict(dataset_mod.DATASET_TABLE) if dataset_mod is not None and hasattr(dataset_mod, "DATASET_TABLE") else None
    orig_models = dict(model_mod.MODEL_TABLE) if model_mod is not None and hasattr(model_mod, "MODEL_TABLE") else None

    yield

    dataset_mod = sys.modules.get("recbole3.dataset")
    if dataset_mod is not None and hasattr(dataset_mod, "DATASET_TABLE") and orig_datasets is not None:
        dataset_mod.DATASET_TABLE.clear()
        dataset_mod.DATASET_TABLE.update(orig_datasets)
    elif dataset_mod is not None and hasattr(dataset_mod, "DATASET_TABLE"):
        for key in list(dataset_mod.DATASET_TABLE):
            if key.startswith("stub_"):
                dataset_mod.DATASET_TABLE.pop(key, None)

    model_mod = sys.modules.get("recbole3.model")
    if model_mod is not None and hasattr(model_mod, "MODEL_TABLE") and orig_models is not None:
        model_mod.MODEL_TABLE.clear()
        model_mod.MODEL_TABLE.update(orig_models)
    elif model_mod is not None and hasattr(model_mod, "MODEL_TABLE"):
        for key in list(model_mod.MODEL_TABLE):
            if key.startswith("stub_"):
                model_mod.MODEL_TABLE.pop(key, None)

    acc_state_mod = sys.modules.get("accelerate.state")
    if acc_state_mod is not None and hasattr(acc_state_mod, "AcceleratorState"):
        acc_state_mod.AcceleratorState._reset_state()

    if orig_cuda_visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda_visible


@pytest.fixture
def stub_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register stub datasets and models for the duration of one test."""
    from tests.stubs import register_stub_tables

    register_stub_tables(monkeypatch)
