from __future__ import annotations

import textwrap

import pytest
from omegaconf import OmegaConf

from recbole3.utils import LazyImport, require_component_cfg, require_component_name
from tests.stubs import run_python_snippet


def test_lazy_import_resolves_only_when_used_and_caches_result() -> None:
    code = textwrap.dedent(
        """
        import sys

        sys.modules.pop("calendar", None)

        from recbole3.utils import LazyImport

        lazy_calendar = LazyImport("calendar", "Calendar")

        assert "calendar" not in sys.modules
        assert repr(lazy_calendar) == "<lazy import calendar:Calendar>"
        # __getattr__ triggers resolution and forwards attribute lookup
        assert lazy_calendar.__name__ == "Calendar"
        assert "calendar" in sys.modules
        resolved_first = lazy_calendar.resolve()
        resolved_second = lazy_calendar.resolve()
        assert resolved_first is resolved_second
        assert lazy_calendar().firstweekday == 0
        """
    )
    proc = run_python_snippet(code)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"


def test_lazy_import_propagates_missing_module_and_attribute_errors() -> None:
    with pytest.raises(ModuleNotFoundError):
        LazyImport("recbole3._nonexistent_module_xyz", "Foo").resolve()

    with pytest.raises(AttributeError):
        LazyImport("math", "_nonexistent_attr_xyz").resolve()


def test_require_component_cfg_and_name_validation() -> None:
    cfg = OmegaConf.create({"model": {"name": "sasrec", "hidden_size": 64}, "bad": "not_a_dict"})

    model_cfg = require_component_cfg(cfg, "model")
    assert require_component_name(model_cfg, "model") == "sasrec"

    with pytest.raises(ValueError, match="Missing `dataset` configuration"):
        require_component_cfg(cfg, "dataset")

    with pytest.raises(TypeError, match="must be a DictConfig"):
        require_component_cfg(cfg, "bad")

    with pytest.raises(ValueError, match="`model.name` must be set"):
        require_component_name(OmegaConf.create({}), "model")

    with pytest.raises(ValueError, match="`model.name` must be set"):
        require_component_name(OmegaConf.create({"name": ""}), "model")
