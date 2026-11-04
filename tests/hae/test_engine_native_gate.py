"""HAE 对 required_ops_native 的原生算子硬门禁测试。"""

from __future__ import annotations

from luban_sculpt.hae.engine import HardwareAwareEngine


_OP = "npu_fused_matmul_scale"
_PROFILE = {
    "required_ops_probe": [_OP],
    "required_ops_native": [_OP],
}


def _engine(*, enable_real_probe: bool = True) -> HardwareAwareEngine:
    engine = HardwareAwareEngine(
        "ascend_910b",
        enable_real_probe=enable_real_probe,
        fallback_on_probe_failure=True,
        mse_threshold=0.05,
    )
    engine._identity = {"vendor": "ascend", "stack": {}}
    return engine


def test_native_required_op_rejects_successful_generic_proxy(monkeypatch) -> None:
    """代理数值测量即使通过，也不能满足原生算子要求。"""
    monkeypatch.setattr(
        "luban_sculpt.hae.engine.probe_one_op",
        lambda *args, **kwargs: {
            "op": _OP,
            "ok": True,
            "latency_ms_p50": 1.0,
            "latency_ms_p99": 1.0,
            "mse": 0.0,
            "message": f"probe op {_OP}: ok (device=cpu, p50=1ms, mse=0)",
            "probe_kind": "generic_proxy",
            "impl": "torch_fp16_matmul_proxy",
        },
    )

    engine = _engine()
    result = engine.probe(_PROFILE)

    assert result.ok is False
    assert result.degraded is False
    assert _OP in result.missing_ops
    item = result.benchmark["ops"][0]
    assert item["ok"] is False
    assert item["native_required"] is True
    assert item["native_verified"] is False
    assert "native implementation required" in item["message"]
    decision = engine.synthesize_decision(_PROFILE, result)
    assert _OP not in decision.probe_passed_ops
    assert _OP in decision.probe_failed_ops


def test_native_required_op_passes_only_when_hal_op_passes(monkeypatch) -> None:
    monkeypatch.setattr(
        "luban_sculpt.hae.engine.probe_one_op",
        lambda *args, **kwargs: {
            "op": _OP,
            "ok": True,
            "latency_ms_p50": 1.0,
            "latency_ms_p99": 1.0,
            "mse": 0.0,
            "message": f"probe op {_OP}: ok (device=npu:0, p50=1ms, mse=0)",
            "probe_kind": "hal_op",
            "impl": "npu_quant_matmul",
        },
    )

    result = _engine().probe(_PROFILE)

    assert result.ok is True
    assert result.missing_ops == []
    item = result.benchmark["ops"][0]
    assert item["native_required"] is True
    assert item["native_verified"] is True


def test_native_required_op_fails_when_real_probe_is_disabled() -> None:
    result = _engine(enable_real_probe=False).probe(_PROFILE)

    assert result.ok is False
    assert result.degraded is False
    assert _OP in result.missing_ops
    assert any("real probe is disabled" in message for message in result.messages)


def test_native_required_op_must_also_be_in_probe_list() -> None:
    profile = {
        "required_ops_probe": [],
        "required_ops_native": [_OP],
    }

    result = _engine().probe(profile)

    assert result.ok is False
    assert _OP in result.missing_ops
    assert any("missing from required_ops_probe" in message for message in result.messages)
