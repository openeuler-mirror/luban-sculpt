"""Vendor toolchain use must not be confused with HAL probe success."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from luban_sculpt.contracts import HwDecision, ProbeResult, QuantIntent
from luban_sculpt.hae.backend_compatibility import inspect_backend_compatibility
from luban_sculpt.hae.engine import load_profile_template
from luban_sculpt.validate.quant_capability import QuantCapabilityError, validate_quant_capability

OP = "npu_fused_matmul_scale"


def _intent(backend="msmodelslim", scheme="ascend_w8a8"):
    return QuantIntent(
        model_id="/tmp/model",
        backend=backend,
        abstract_scheme=scheme,
        infer_runtime="vllm_ascend",
        backend_options={"quant_type": "w8a8"},
    )


def _failed_probe(kind="generic_proxy"):
    return ProbeResult(
        ok=False,
        degraded=False,
        missing_ops=[OP],
        messages=["native implementation required"],
        benchmark={"ops": [{
            "op": OP, "ok": False, "probe_kind": kind,
            "impl": "torch_fp16_matmul_proxy" if kind == "generic_proxy" else "unknown",
            "native_required": True, "native_verified": False,
        }]},
    )


def _profile():
    return load_profile_template("ascend_910b")


def test_independent_msmodelslim_can_quantize_despite_failed_hal_probe():
    """HAL still fails truthfully, but vendor-owned backend has no HAL dependency."""
    probe = _failed_probe()
    validate_quant_capability(
        _intent(), HwDecision(profile_id="ascend_910b", vendor="ascend"), _profile(), probe
    )
    assert probe.ok is False and probe.missing_ops == [OP]
    assert probe.benchmark["ops"][0]["native_verified"] is False


def test_vendor_backend_that_requires_native_hal_op_is_blocked():
    profile = _profile()
    profile["backends"]["msmodelslim"]["required_hal_ops"] = [OP]
    with pytest.raises(QuantCapabilityError, match="requires native HAL ops"):
        validate_quant_capability(
            _intent(), HwDecision(profile_id="ascend_910b", vendor="ascend"),
            profile, _failed_probe(),
        )


def test_failed_stack_check_is_not_waived_by_vendor_policy():
    probe = _failed_probe()
    probe.missing_ops.append("stack:ascend_w8a8:cann>=8.0")
    with pytest.raises(QuantCapabilityError, match="Non-operator probe failure"):
        validate_quant_capability(
            _intent(), HwDecision(profile_id="ascend_910b", vendor="ascend"),
            _profile(), probe,
        )


def test_unscoped_non_vendor_backend_keeps_original_probe_gate():
    profile = _profile()
    profile["backends"]["other"] = {"enabled": True}
    with pytest.raises(QuantCapabilityError, match="Probe failed"):
        validate_quant_capability(
            _intent("other"), HwDecision(profile_id="ascend_910b", vendor="ascend"),
            profile, _failed_probe(),
        )


def test_msmodelslim_report_missing_cli_blocks_real_run(monkeypatch):
    monkeypatch.delenv("LUBAN_MSMODELSLIM_DRY_RUN", raising=False)
    monkeypatch.setattr(
        "luban_sculpt.backends.msmodelslim.runner.is_msmodelslim_available",
        lambda: False,
    )
    result = inspect_backend_compatibility(
        backend="msmodelslim", scheme="ascend_w8a8", profile=_profile(),
        backend_options={"quant_type": "w8a8"},
    )
    assert result["status"] == "unavailable" and not result["ok"]
    assert result["model_support"] == "not_verified"
    assert result["required_hal_ops"] == []


def test_msmodelslim_dry_run_is_explicit_and_distinguishable(monkeypatch):
    monkeypatch.setenv("LUBAN_MSMODELSLIM_DRY_RUN", "1")
    monkeypatch.setattr(
        "luban_sculpt.backends.msmodelslim.runner.is_msmodelslim_available",
        lambda: False,
    )
    result = inspect_backend_compatibility(
        backend="msmodelslim", scheme="ascend_w8a8", profile=_profile(),
    )
    assert result["status"] == "dry_run" and result["ok"] is True
    assert result["tool_available"] is False
    assert "no model quantization" in result["reason"]


def test_incompatible_quant_type_is_blocked_even_in_dry_run(monkeypatch):
    monkeypatch.setenv("LUBAN_MSMODELSLIM_DRY_RUN", "1")
    result = inspect_backend_compatibility(
        backend="msmodelslim", scheme="ascend_fp8", profile=_profile(),
        backend_options={"quant_type": "fp8"},
    )
    assert not result["ok"] and result["status"] == "incompatible"


def test_llm_compressor_route_remains_untouched():
    result = inspect_backend_compatibility(
        backend="llm_compressor", scheme="fp8_dynamic", profile={},
    )
    assert result["status"] == "not_checked" and result["ok"]


def _mock_ascend_hardware_detection(monkeypatch):
    """Integration-route tests must not initialize real torch_npu/CANN.

    Only the HAL probe result is under test; hardware identity is fixed so
    the pipeline can reach backend preflight deterministically on any host.
    """
    monkeypatch.setattr(
        "luban_sculpt.hae.engine.detect_hardware",
        lambda: {
            "device_name": "Ascend 910B",
            "vendor": "ascend",
            "stack": {"cann": "8.0"},
            "source": "test",
        },
    )
    monkeypatch.setattr(
        "luban_sculpt.hae.engine.detect_topology_cann",
        lambda: "hccs_ring",
    )


def test_pipeline_preserves_failed_probe_but_routes_msmodelslim(tmp_path, monkeypatch):
    """Full path: failed native probe is reported while independent toolchain runs.

    This is an explicit dry-run, so it must NOT assert real quantization occurred.
    """
    from luban_sculpt.pipeline import QuantPipeline
    from luban_sculpt.hae.engine import HardwareAwareEngine
    from tests.paths import QWEN25_EXAMPLE
    from tests.recipe_materialize import materialize_recipe

    _mock_ascend_hardware_detection(monkeypatch)
    # Reproduce running pytest directly from a source checkout without the
    # package's pyproject entry points installed.
    monkeypatch.setattr("luban_sculpt.backends.base.entry_points", lambda **_kw: [])
    monkeypatch.setenv("LUBAN_MSMODELSLIM_DRY_RUN", "1")
    monkeypatch.setattr(HardwareAwareEngine, "probe", lambda self, profile: _failed_probe())

    recipe = materialize_recipe(QWEN25_EXAMPLE, tmp_path / "recipe.yaml", precision="w8a8")
    root = tmp_path / "output"
    artifact = QuantPipeline(profile_name="ascend_910b").run(recipe, root)

    probe_report = json.loads((root / "hal_vendor_probe.json").read_text(encoding="utf-8"))
    compat = json.loads((artifact.output_dir / "backend_compatibility.json").read_text(encoding="utf-8"))
    exec_report = json.loads((artifact.output_dir / "quant_execution.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "pipeline_manifest.json").read_text(encoding="utf-8"))

    assert probe_report["probe_ok"] is False
    assert probe_report["probe_ops"][0]["native_verified"] is False
    assert compat["required_hal_ops"] == []
    assert compat["status"] == "dry_run"
    assert exec_report["status"] == "dry_run"
    assert manifest["stages"][0]["execution_status"] == "dry_run"
    assert manifest["hal_probe_report"] == str(root / "hal_vendor_probe.json")
    repack = json.loads((artifact.output_dir / "manifest.json").read_text(encoding="utf-8"))["repack_applied"]
    assert any("(stub)" in s for s in repack)


def test_pipeline_missing_vendor_cli_stops_after_writing_preflight(tmp_path, monkeypatch):
    """A missing CLI must never yield a successful quant stub artifact."""
    from luban_sculpt.pipeline import QuantPipeline
    from luban_sculpt.hae.engine import HardwareAwareEngine
    from tests.paths import QWEN25_EXAMPLE
    from tests.recipe_materialize import materialize_recipe

    _mock_ascend_hardware_detection(monkeypatch)
    monkeypatch.delenv("LUBAN_MSMODELSLIM_DRY_RUN", raising=False)
    monkeypatch.setattr(
        "luban_sculpt.backends.msmodelslim.runner.is_msmodelslim_available", lambda: False
    )
    monkeypatch.setattr(HardwareAwareEngine, "probe", lambda self, profile: _failed_probe())
    recipe = materialize_recipe(QWEN25_EXAMPLE, tmp_path / "recipe.yaml", precision="w8a8")
    root = tmp_path / "output"
    with pytest.raises(QuantCapabilityError, match="compatibility failed"):
        QuantPipeline(profile_name="ascend_910b").run(recipe, root)
    assert (root / "hal_vendor_probe.json").is_file()
    report = json.loads(
        (root / "stage_0_msmodelslim" / "backend_compatibility.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "unavailable" and not report["ok"]
    assert not (root / "stage_0_msmodelslim" / "manifest.json").exists()
