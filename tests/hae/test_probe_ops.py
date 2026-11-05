"""HAE ``probe_ops``：量化相关算子探测单测。"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from luban_sculpt.hae.probe_ops import (
    _hal_op_runner,
    _matmul_probe,
    _pick_device,
    probe_one_op,
)


@pytest.fixture(autouse=True)
def _reset_hal_state():
    """隔离 HAL 的可用性缓存和 torch_npu API 解析缓存，避免测试顺序互相污染。"""
    from luban_sculpt.hal import ops_ascend
    from luban_sculpt.hal.ops import clear_availability_cache

    clear_availability_cache()
    ops_ascend._RESOLVED = None
    yield
    clear_availability_cache()
    ops_ascend._RESOLVED = None


def _disable_torch_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟无 torch_npu 环境：拦截 import 并清掉 ops_ascend 的模块级缓存。"""
    import builtins
    import sys

    from luban_sculpt.hal import ops_ascend

    real_import = builtins.__import__

    def _no_torch_npu(name: str, *args, **kwargs):
        if name == "torch_npu":
            raise ImportError("mocked: no torch_npu")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_torch_npu)
    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    monkeypatch.setattr(ops_ascend, "_RESOLVED", None)


def test_matmul_probe_cpu_returns_latency_and_mse() -> None:
    """无加速卡时在 CPU 上跑 FP16 matmul，应给出有限延迟与非负 MSE。"""
    p50, mse = _matmul_probe("cpu")
    assert p50 >= 0.0
    assert mse >= 0.0


def test_probe_one_op_default_gemm_ok() -> None:
    """未在映射表中的算子回退到通用 matmul probe，默认应通过。"""
    result = probe_one_op(
        "cuda_fp8_gemm",
        vendor="unknown",
        timeout_sec=30.0,
        latency_threshold_ms=None,
        mse_threshold=0.01,
    )
    assert result["ok"] is True
    assert result["op"] == "cuda_fp8_gemm"
    assert result["latency_ms_p50"] is not None
    assert result["mse"] is not None
    assert "ok" in result["message"]


@pytest.mark.parametrize(
    "op",
    ["acl_int8_gemm", "npu_fused_matmul_scale", "acl_fp8_block"],
)
def test_probe_quant_ops_registered(op: str) -> None:
    """Profile 中常见的量化/融合 GEMM 类算子均可探测。"""
    result = probe_one_op(
        op,
        vendor="unknown",
        timeout_sec=30.0,
        latency_threshold_ms=None,
        mse_threshold=1.0,  # CPU FP16 宽松一点
    )
    assert result["ok"] is True
    assert result["latency_ms_p50"] is not None


def test_probe_forced_fail_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUBAN_PROBE_FAIL_OPS", "acl_int8_gemm,other_op")
    result = probe_one_op(
        "acl_int8_gemm",
        vendor="ascend",
        timeout_sec=5.0,
        latency_threshold_ms=None,
        mse_threshold=0.01,
    )
    assert result["ok"] is False
    assert "forced fail" in result["message"]
    assert result["latency_ms_p50"] is None


def test_probe_fails_when_mse_exceeds_threshold() -> None:
    with (
        patch.dict(
            "luban_sculpt.hae.probe_ops._OP_RUNNERS",
            {"acl_fp8_block": lambda _d: (1.0, 0.5)},
        ),
        patch("luban_sculpt.hae.probe_ops._pick_device", return_value="cpu"),
    ):
        result = probe_one_op(
            "acl_fp8_block",
            vendor="ascend",
            timeout_sec=5.0,
            latency_threshold_ms=None,
            mse_threshold=0.01,
        )
    assert result["ok"] is False
    assert "mse=" in result["message"]


def test_probe_fails_when_latency_exceeds_threshold() -> None:
    with (
        patch.dict(
            "luban_sculpt.hae.probe_ops._OP_RUNNERS",
            {"acl_int8_gemm": lambda _d: (100.0, 0.0)},
        ),
        patch("luban_sculpt.hae.probe_ops._pick_device", return_value="cpu"),
    ):
        result = probe_one_op(
            "acl_int8_gemm",
            vendor="ascend",
            timeout_sec=5.0,
            latency_threshold_ms=10.0,
            mse_threshold=0.01,
        )
    assert result["ok"] is False
    assert "p50=" in result["message"]


def test_probe_timeout() -> None:
    def _hang(_device: str) -> tuple[float, float]:
        import time

        time.sleep(2.0)
        return 0.0, 0.0

    with patch.dict("luban_sculpt.hae.probe_ops._OP_RUNNERS", {"slow_op": _hang}):
        result = probe_one_op(
            "slow_op",
            vendor="unknown",
            timeout_sec=0.1,
            latency_threshold_ms=None,
            mse_threshold=0.01,
        )
    assert result["ok"] is False
    assert "timeout" in result["message"]


def test_pick_device_falls_back_to_cpu() -> None:
    assert _pick_device("unknown") == "cpu"


def test_pick_device_handles_torch_npu_init_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch_npu 导入阶段的 RuntimeError 也应安全回退，不让单测/HAE 崩溃。"""
    import builtins

    real_import = builtins.__import__

    def _broken_torch_npu(name: str, *args, **kwargs):
        if name == "torch_npu":
            raise RuntimeError("Rendezvous handler for parallel:// already registered")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _broken_torch_npu)
    assert _pick_device("ascend") == "cpu"


# ---------------------------------------------------------------------------
# 诚实探测分类：hal_op / generic_proxy / forced_fail
# ---------------------------------------------------------------------------


def test_probe_result_carries_probe_kind_fields() -> None:
    """所有探测结果必须带 probe_kind/impl，诚实标注走了哪条路。"""
    result = probe_one_op(
        "cuda_fp8_gemm",
        vendor="unknown",
        timeout_sec=30.0,
        latency_threshold_ms=None,
        mse_threshold=0.01,
    )
    assert "probe_kind" in result
    assert "impl" in result
    # 无 HAL 算子时必须标为通用代理，不得冒充厂商算子
    assert result["probe_kind"] == "generic_proxy"
    assert result["impl"] == "torch_fp16_matmul_proxy"


def test_probe_forced_fail_carries_kind() -> None:
    import os

    with patch.dict(os.environ, {"LUBAN_PROBE_FAIL_OPS": "some_op"}):
        result = probe_one_op(
            "some_op",
            vendor="unknown",
            timeout_sec=1.0,
            latency_threshold_ms=None,
            mse_threshold=0.01,
        )
    assert result["probe_kind"] == "forced_fail"
    assert result["impl"] is None


def test_probe_npu_op_degrades_to_generic_proxy_without_npu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """无 torch_npu 环境下，npu_fused_matmul_scale 必须诚实退回通用代理。"""
    _disable_torch_npu(monkeypatch)
    result = probe_one_op(
        "npu_fused_matmul_scale",
        vendor="ascend",
        timeout_sec=30.0,
        latency_threshold_ms=None,
        mse_threshold=1.0,
    )
    # 关键断言：没有 NPU 时不能自称真验证了厂商算子
    assert result["probe_kind"] == "generic_proxy"
    assert result["impl"] == "torch_fp16_matmul_proxy"
    # ok 判定不变，避免无卡环境全红
    assert result["ok"] is True


def test_hal_op_runner_returns_none_for_unavailable_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HAL 算子不可用时 _hal_op_runner 返回 None → 探测走通用代理。"""
    _disable_torch_npu(monkeypatch)
    assert _hal_op_runner("npu_fused_matmul_scale") is None


def test_hal_op_runner_available_op() -> None:
    """HAL 算子可用时返回 (runner, impl)，runner 可产出 (p50, mse)。"""
    torch = pytest.importorskip("torch")
    runner, impl = _hal_op_runner("generic_fake_quant")
    assert runner is not None
    assert impl == "hal:generic_fake_quant"
    p50, mse = runner("cpu")
    assert p50 >= 0.0
    assert mse >= 0.0


def test_probe_hal_op_runs_real_op() -> None:
    """有 torch 时，generic_fake_quant 在 HAL 注册表可用 → 探测走真算子路径。"""
    pytest.importorskip("torch")
    result = probe_one_op(
        "generic_fake_quant",
        vendor="unknown",
        timeout_sec=30.0,
        latency_threshold_ms=None,
        mse_threshold=1.0,
    )
    assert result["probe_kind"] == "hal_op"
    assert result["impl"] == "hal:generic_fake_quant"
    assert result["ok"] is True
