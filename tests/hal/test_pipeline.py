"""HALPipeline.calib_forward：经算子注册表真调度（位置 A 接通点）单测。"""

from __future__ import annotations

import builtins
import sys
import unittest.mock as mock

import pytest

from luban_sculpt.contracts import CalibFusion, HwDecision
from luban_sculpt.hal import ops_ascend
from luban_sculpt.hal.ops import clear_availability_cache
from luban_sculpt.hal.pipeline import HALPipeline

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _reset_caches():
    clear_availability_cache()
    saved = ops_ascend._RESOLVED
    ops_ascend._RESOLVED = None
    yield
    ops_ascend._RESOLVED = saved
    clear_availability_cache()


def _hw(calib_fusion: CalibFusion = CalibFusion.GENERIC) -> HwDecision:
    return HwDecision(profile_id="test", vendor="unknown", calib_fusion=calib_fusion)


def test_calib_forward_none_tensor_keeps_stub_contract() -> None:
    """dry-run/stub 后端传 None 张量：保持旧契约（返回 dict），并记录选中 kernel。"""
    hal = HALPipeline(hw=_hw())
    out = hal.calib_forward("stub_layer", None)
    assert out == {"kernel": "generic_fake_quant", "layer": "stub_layer", "tensor_ref": None}
    assert "calib_kernel:generic_fake_quant(stub)" in hal.repack_log


def test_calib_forward_dispatches_real_generic_op() -> None:
    """generic scheme → 真调 generic_fake_quant：输出同形状且为量化后张量。"""
    hal = HALPipeline(hw=_hw())
    x = torch.randn(8, 8)
    out = hal.calib_forward("layer0", x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == x.shape
    amax = float(torch.amax(torch.abs(x)).item())
    assert torch.allclose(out, x, atol=amax / 127 * 1.5)
    assert "calib_kernel:generic_fake_quant" in hal.repack_log


def _w8a8_ref(x: "torch.Tensor", w: "torch.Tensor") -> "torch.Tensor":
    """独立 W8A8 参考实现（与 ops_ascend 量化公式交叉验证）。"""

    def _quant(t):
        t32 = t.float()
        amax = float(t32.abs().max().item())
        s = amax / 127.0 if amax > 0 else 1.0
        return torch.clamp(torch.round(t32 / s), -127, 127), s

    x_q, xs = _quant(x)
    w_q, ws = _quant(w)
    return ((xs * ws) * (x_q @ w_q.t())).to(torch.float16)


def test_calib_forward_npu_degraded_keeps_matmul_semantics() -> None:
    """选中 NPU 融合算子但本机无 NPU → 仍调用算子（内部降级为 W8A8 模拟），日志标 (degraded)。"""
    real_import = builtins.__import__

    def _no_torch_npu(name, *args, **kwargs):
        if name == "torch_npu":
            raise ImportError("mocked: no torch_npu")
        return real_import(name, *args, **kwargs)

    hal = HALPipeline(hw=_hw(CalibFusion.CUBE_FUSED_MATMUL_SCALE))
    assert hal.select_calib_kernel() == "npu_fused_matmul_scale"

    with mock.patch.object(builtins, "__import__", _no_torch_npu):
        sys.modules.pop("torch_npu", None)
        ops_ascend._RESOLVED = None
        x = torch.randn(4, 4)
        w = torch.randn(4, 4)
        out = hal.calib_forward("layer0", x, weight=w)

    # W8A8 语义保持：降级路径为 per-tensor int8 假量化模拟（非裸 fp16 matmul）
    ref = _w8a8_ref(x, w)
    assert torch.allclose(out.float(), ref.float(), atol=1e-3)
    # 且粗对齐 fp16 matmul（量化误差量级内）
    ref_fp16 = torch.matmul(x, w.transpose(-1, -2))
    assert torch.allclose(out.float(), ref_fp16.float(), atol=0.15)
    assert "calib_kernel:npu_fused_matmul_scale(degraded)" in hal.repack_log


def test_calib_forward_matmul_kernel_with_weight() -> None:
    """NPU 算子的优雅降级路径接受 weight 参数，数值等于 W8A8 模拟参考。"""
    real_import = builtins.__import__

    def _no_torch_npu(name, *args, **kwargs):
        if name == "torch_npu":
            raise ImportError("mocked: no torch_npu")
        return real_import(name, *args, **kwargs)

    hal = HALPipeline(hw=_hw(CalibFusion.CUBE_FUSED_MATMUL_SCALE))
    x = torch.randn(4, 4)
    w = torch.randn(4, 4)
    with mock.patch.object(builtins, "__import__", _no_torch_npu):
        sys.modules.pop("torch_npu", None)
        ops_ascend._RESOLVED = None
        out = hal.calib_forward("layer0", x, weight=w)
    ref = _w8a8_ref(x, w)
    assert torch.allclose(out.float(), ref.float(), atol=1e-3)


def test_calib_forward_unregistered_kernel_falls_back_to_generic() -> None:
    """profile 映射到未注册的 kernel（如 hipblas_gemm_epilogue）→ 通用兜底并标注。"""
    hal = HALPipeline(hw=_hw(CalibFusion.SIMT_SPLIT_EPILOGUE))
    x = torch.randn(4, 4)
    out = hal.calib_forward("layer0", x)
    assert isinstance(out, torch.Tensor) and out.shape == x.shape
    assert (
        "calib_kernel:generic_fake_quant(fallback_for:hipblas_gemm_epilogue)"
        in hal.repack_log
    )


def test_calib_forward_marks_runtime_native_fallback_as_degraded() -> None:
    """available() 预探测通过，但实际调用降级时，日志仍必须标记 degraded。"""

    class _RuntimeFallbackOp:
        last_call_native = True

        def available(self) -> bool:
            return True

        def __call__(self, tensor, weight=None, **kwargs):
            self.last_call_native = False
            return tensor

    op = _RuntimeFallbackOp()
    hal = HALPipeline(hw=_hw(CalibFusion.CUBE_FUSED_MATMUL_SCALE))
    x = torch.randn(4, 4)

    with mock.patch("luban_sculpt.hal.pipeline.resolve_op", return_value=op):
        out = hal.calib_forward("layer0", x)

    assert out is x
    assert "calib_kernel:npu_fused_matmul_scale(degraded)" in hal.repack_log
