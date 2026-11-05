"""Built-in backend routing also works from an uninstalled source checkout."""

from __future__ import annotations

import pytest

from luban_sculpt.backends import base
from luban_sculpt.backends.msmodelslim.runner import MsModelSlimBackend


def test_source_checkout_without_entry_points_registers_vendor_backends(monkeypatch):
    monkeypatch.setattr(base, "entry_points", lambda **_kw: [])
    registry = base.BackendRegistry()
    assert "msmodelslim" in registry.registered()
    assert "llm_compressor" in registry.registered()
    assert isinstance(registry.get("msmodelslim"), MsModelSlimBackend)
    assert "msmodelslim" in registry._backends  # lazily cached after resolution


def test_external_entry_point_can_override_builtin(monkeypatch):
    class OverrideMsModelSlimBackend(base.QuantBackend):
        name = "msmodelslim"

        def quantize(self, plan, output_dir):
            raise NotImplementedError

    class Plugin:
        name = "msmodelslim"

        def load(self):
            return OverrideMsModelSlimBackend

    monkeypatch.setattr(base, "entry_points", lambda **_kw: [Plugin()])
    registry = base.BackendRegistry()
    assert isinstance(registry.get("msmodelslim"), OverrideMsModelSlimBackend)


def test_unknown_backend_reports_known_builtin_names(monkeypatch):
    monkeypatch.setattr(base, "entry_points", lambda **_kw: [])
    with pytest.raises(KeyError, match="Unknown backend 'does_not_exist'") as exc:
        base.BackendRegistry().get("does_not_exist")
    assert "msmodelslim" in str(exc.value)
