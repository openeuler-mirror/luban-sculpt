"""Detection failures must not be confused with successfully verified NPU ops."""

from __future__ import annotations

import builtins

from luban_sculpt.hae import detect_hw


def test_torch_npu_runtime_init_failure_allows_hardware_fallback(monkeypatch, caplog):
    """An import-time rendezvous error must not crash the full HAE pipeline."""
    real_import = builtins.__import__

    def fail_npu_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise RuntimeError("Rendezvous handler for parallel:// already registered")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_npu_import)
    monkeypatch.setattr(detect_hw, "_detect_via_torch_cuda", lambda: None)
    monkeypatch.setattr(detect_hw, "_detect_via_torch_hip", lambda: None)
    monkeypatch.setattr(
        detect_hw,
        "_detect_via_smi",
        lambda: {
            "device_name": "Ascend 910B",
            "vendor": "ascend",
            "stack": {"cann": "8.0"},
            "source": "smi",
        },
    )

    identity = detect_hw.detect_hardware()

    assert identity["vendor"] == "ascend"
    assert identity["source"] == "smi"
    assert "torch_npu hardware detection initialization failed" in caplog.text


def test_torch_npu_import_failure_does_not_claim_native_api(monkeypatch):
    """No torch_npu API => device detection must not claim source='api'."""
    real_import = builtins.__import__

    def fail_npu_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise OSError("cannot load libtorch_npu.so")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_npu_import)
    assert detect_hw._detect_via_torch_npu() is None
