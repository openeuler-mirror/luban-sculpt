"""华为 Ascend NPU 上量化算子探测测试（默认关闭）。

开启方式::

    LUBAN_TEST_NPU=1 pytest tests/hae/test_probe_ops_npu.py -q

可选::

    LUBAN_TEST_NPU_PROFILE=ascend_910b   # 默认 ascend_910b
"""

from __future__ import annotations

import os

import pytest

from luban_sculpt.hae.probe_ops import _matmul_probe, _pick_device, probe_one_op
from luban_sculpt.hal import ops_ascend
from luban_sculpt.hal.ops import clear_availability_cache

_TRUE = {"1", "true", "yes", "on"}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _npu_suite_enabled() -> bool:
    return _env_flag("LUBAN_TEST_NPU")


def _npu_profile_name() -> str:
    return os.environ.get("LUBAN_TEST_NPU_PROFILE", "ascend_910b").strip() or "ascend_910b"


pytestmark = pytest.mark.skipif(
    not _npu_suite_enabled(),
    reason="NPU probe tests disabled; set LUBAN_TEST_NPU=1 to enable",
)


@pytest.fixture(scope="module", autouse=True)
def _require_npu_when_enabled():
    """只在显式启用真机测试后才导入 torch_npu，避免收集阶段初始化 NPU。"""
    if not _npu_suite_enabled():
        return

    try:
        import torch
        import torch_npu  # noqa: F401

        ready = bool(getattr(torch, "npu", None) and torch.npu.is_available())
    except Exception as exc:  # noqa: BLE001 — torch_npu 初始化可能抛 RuntimeError
        pytest.skip(f"NPU initialization failed: {type(exc).__name__}: {exc}")

    if not ready:
        pytest.skip("torch_npu is not available or no Ascend device")


@pytest.fixture(scope="module", autouse=True)
def _reset_hal_caches():
    clear_availability_cache()
    ops_ascend._RESOLVED = None
    yield
    clear_availability_cache()
    ops_ascend._RESOLVED = None


def test_npu_pick_device_ascend() -> None:
    assert _pick_device("ascend").startswith("npu")


def test_npu_matmul_probe_on_device() -> None:
    p50, mse = _matmul_probe("npu:0")
    assert p50 >= 0.0
    assert mse >= 0.0
    assert p50 < 5000.0


@pytest.mark.parametrize(
    "op",
    [
        "acl_int8_gemm",
        "npu_fused_matmul_scale",  # ascend_910b required_ops_probe
        "acl_fp8_block",
    ],
)
def test_npu_ascend_quant_ops_probe_one_op(op: str) -> None:
    """在 Ascend NPU 上探测华为侧量化算子名。

    - ``npu_fused_matmul_scale``：HAL 注册表里真实可用 → 必须走 ``hal_op``
      路径（真调 ``torch_npu.npu_quant_matmul``），impl 标真实 API 名；
    - 其余未注册算子名：诚实退回 ``generic_proxy``。
    """
    result = probe_one_op(
        op,
        vendor="ascend",
        timeout_sec=120.0,
        latency_threshold_ms=None,
        mse_threshold=0.05,
    )
    assert result["ok"] is True, result["message"]
    assert result["latency_ms_p50"] is not None
    assert "npu" in result["message"]
    if op == "npu_fused_matmul_scale":
        assert result["probe_kind"] == "hal_op", result
        assert result["impl"] in ("npu_quant_matmul", "npu.npu_quant_matmul"), result
    else:
        assert result["probe_kind"] == "generic_proxy", result


def test_npu_hal_op_native_w8a8_call() -> None:
    """真机直接调 HAL 算子：native 调 npu_quant_matmul 且数值对齐。

    探测语义对齐后，MSE 只剩 int8 矩阵乘累加精度差异，量化天然误差不进 MSE。
    """
    import torch

    from luban_sculpt.hal.ops import resolve_op

    op = resolve_op("npu_fused_matmul_scale")
    assert op is not None
    # available() 含小规模真跑验证：签名/格式不兼容会诚实返回 False
    assert op.available() is True
    assert op.resolved_path in ("npu_quant_matmul", "npu.npu_quant_matmul")

    x = torch.randn(64, 64, dtype=torch.float16, device="npu:0")
    w = torch.randn(64, 64, dtype=torch.float16, device="npu:0")
    out = op(x, w)
    torch.npu.synchronize()

    assert op.last_call_native is True
    assert out.device.type == "npu"
    assert tuple(out.shape) == (64, 64)

    # 独立 W8A8 参考（与 ops_ascend 量化公式交叉验证）
    def _quant(t):
        t32 = t.detach().float().cpu()
        amax = float(t32.abs().max().item())
        s = amax / 127.0 if amax > 0 else 1.0
        return torch.clamp(torch.round(t32 / s), -127, 127), s

    x_q, xs = _quant(x)
    w_q, ws = _quant(w)
    ref = ((xs * ws) * (x_q @ w_q.t())).to(torch.float16).float()
    mse = float(torch.mean((out.float().cpu() - ref) ** 2).item())
    assert mse < 0.01, f"W8A8 native output mismatch: mse={mse}"


def test_npu_int8_weight_dequant_gemm() -> None:
    """简易 W8A16：INT8 权重反量化后与 FP16 激活做 GEMM（NPU）。"""
    import torch

    device = "npu:0"
    n, k = 128, 128
    w_i8 = torch.randint(-128, 127, (n, k), device=device, dtype=torch.int8)
    scale = torch.randn(n, device=device, dtype=torch.float16).abs() + 1e-3
    x = torch.randn(k, n, device=device, dtype=torch.float16)

    torch.npu.synchronize()
    w = w_i8.to(torch.float16) * scale[:, None]
    y = w @ x
    torch.npu.synchronize()

    assert y.shape == (n, n)
    assert torch.isfinite(y).all()

    ref = (w_i8.float() * scale[:, None].float()) @ x.float()
    mse = float(torch.mean((y.float() - ref) ** 2).item())
    assert mse < 1.0


def test_npu_hae_probe_profile_required_ops() -> None:
    """端到端：按 Ascend profile 的 required_ops 在 NPU 上 probe。"""
    from luban_sculpt.hae.engine import HardwareAwareEngine, load_profile_template

    profile_name = _npu_profile_name()
    profile = load_profile_template(profile_name)
    ops = list(profile.get("required_ops_probe") or [])
    assert ops, f"{profile_name} should declare required_ops_probe"

    from luban_sculpt.hae.profile_fields import profile_soc_key

    hae = HardwareAwareEngine(
        profile_name,
        enable_real_probe=True,
        fallback_on_probe_failure=False,
        mse_threshold=0.05,
    )
    hae._identity = {
        "device_name": profile.get("display_name") or profile_soc_key(profile) or "Ascend",
        "vendor": "ascend",
        "stack": {"cann": os.environ.get("CANN_VERSION", "unknown")},
        "source": "test",
    }
    probe = hae.probe(profile)
    assert probe.ok is True, probe.messages
    assert probe.missing_ops == []
    assert any("npu" in m for m in probe.messages)
    native_ops = [
        item
        for item in probe.benchmark.get("ops", [])
        if item.get("native_required")
    ]
    assert native_ops, "profile must exercise at least one required native op"
    assert all(item.get("native_verified") is True for item in native_ops), native_ops
    assert any(
        item.get("probe_kind") == "hal_op"
        and item.get("impl") in ("npu_quant_matmul", "npu.npu_quant_matmul")
        for item in native_ops
    ), native_ops
