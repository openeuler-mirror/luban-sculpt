"""HAL 算子注册表单测：注册/解析/可用性/通用兜底算子。"""

from __future__ import annotations

import pytest

from luban_sculpt.hal import ops_ascend
from luban_sculpt.hal.ops import (
    HalOp,
    clear_availability_cache,
    list_op_names,
    register_op,
    resolve_op,
)

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _reset_availability_cache():
    clear_availability_cache()
    ops_ascend._RESOLVED = None
    yield
    clear_availability_cache()
    ops_ascend._RESOLVED = None


def test_builtin_ops_registered() -> None:
    names = list_op_names()
    assert "generic_fake_quant" in names
    assert "npu_fused_matmul_scale" in names


def test_resolve_op_returns_instance_with_name() -> None:
    op = resolve_op("generic_fake_quant")
    assert op is not None
    assert op.name == "generic_fake_quant"
    assert resolve_op("no_such_op") is None


def test_generic_fake_quant_available_and_numeric() -> None:
    op = resolve_op("generic_fake_quant")
    assert op is not None
    assert op.available() is True

    x = torch.randn(16, 16)
    out = op(x)
    assert out.shape == x.shape
    # 8bit 对称量化误差不超过半个 step 量级
    amax = float(torch.amax(torch.abs(x)).item())
    assert torch.allclose(out, x, atol=amax / 127 * 1.5)


def test_generic_fake_quant_fixed_scale() -> None:
    op = resolve_op("generic_fake_quant")
    assert op is not None
    x = torch.tensor([0.0, 0.25, -0.25])
    out = op(x, scale=0.25, num_bits=8)
    assert torch.allclose(out, x, atol=0.25)


def test_npu_op_unavailable_without_torch_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """无 torch_npu 环境下必须诚实返回不可用，而不是假装可用。"""
    import builtins

    real_import = builtins.__import__

    def _no_torch_npu(name: str, *args, **kwargs):
        if name == "torch_npu":
            raise ImportError("mocked: no torch_npu")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_torch_npu)
    op = resolve_op("npu_fused_matmul_scale")
    assert op is not None
    assert op.available() is False


def test_npu_op_call_fallback_w8a8_simulation() -> None:
    """无 NPU 时直接调用，应走 torch W8A8 模拟路径并诚实标注非 native。

    参考实现独立写（与 ops_ascend 的量化公式交叉验证）。
    """
    op = resolve_op("npu_fused_matmul_scale")
    assert op is not None
    assert op.is_w8a8 is True
    x = torch.randn(8, 8)
    w = torch.randn(8, 8)
    out = op(x, w)

    def _quant(t):
        t32 = t.float()
        amax = float(t32.abs().max().item())
        s = amax / 127.0 if amax > 0 else 1.0
        return torch.clamp(torch.round(t32 / s), -127, 127), s

    x_q, xs = _quant(x)
    w_q, ws = _quant(w)
    ref = ((xs * ws) * (x_q @ w_q.t())).to(torch.float16)
    # atol 兜底 BLAS 不同累加顺序的末位抖动
    assert torch.allclose(out.float(), ref.float(), atol=1e-3)
    # CPU 上（或无 torch_npu 时）必然不是 native 调用
    assert op.last_call_native is False


def test_npu_op_call_fallback_scale_multiplied() -> None:
    """外部 scale 参数应乘在 W8A8 输出上。"""
    op = resolve_op("npu_fused_matmul_scale")
    assert op is not None
    x = torch.randn(4, 4)
    w = torch.randn(4, 4)
    out = op(x, w, scale=2.0)
    base = op(x, w)
    assert torch.allclose(out.float(), (base.float() * 2.0), atol=1e-3)


def test_register_op_custom_and_available_caching() -> None:
    calls = {"n": 0}

    @register_op("_test_probe_counter_op")
    class _CounterOp(HalOp):
        def _probe(self) -> bool:
            calls["n"] += 1
            return True

        def __call__(self, x, weight=None, **kwargs):
            return x

    op = resolve_op("_test_probe_counter_op")
    assert op is not None
    assert op.available() is True
    assert op.available() is True
    assert calls["n"] == 1  # 探测只发生一次（进程级缓存）
    assert "_test_probe_counter_op" in list_op_names()


def test_w8a8_resolver_does_not_accept_w8a16_dequant_api() -> None:
    """An available W8A16 dequant API must not be labelled as W8A8."""
    from types import SimpleNamespace

    vendor = SimpleNamespace(npu_quant_matmul_dequant=lambda *a, **k: None)
    assert ops_ascend._resolve_npu_fn(vendor) is None


def test_w8a8_resolver_prefers_quant_matmul_when_both_exist() -> None:
    from types import SimpleNamespace

    def _w8a8(*args, **kwargs):
        return None

    vendor = SimpleNamespace(
        npu_quant_matmul_dequant=lambda *a, **k: None,
        npu_quant_matmul=_w8a8,
    )
    assert ops_ascend._resolve_npu_fn(vendor) == ("npu_quant_matmul", _w8a8)


def test_w8a8_native_uses_three_args_with_packed_fused_scale() -> None:
    from types import SimpleNamespace

    x = torch.randint(-10, 10, (64, 64), dtype=torch.int8)
    w = torch.randint(-10, 10, (64, 64), dtype=torch.int8)
    calls = []

    def _trans(scale):
        calls.append(("trans", scale.clone()))
        assert scale.dtype == torch.float32
        assert tuple(scale.shape) == (1,)
        return torch.ones(1, dtype=torch.int64)

    def _w8a8(a, b, scale, *, output_dtype):
        calls.append(("matmul", (a, b, scale, output_dtype)))
        assert a is x and b is w
        assert scale.dtype == torch.int64
        assert output_dtype == torch.float16
        return torch.zeros(64, 64, dtype=output_dtype)

    result = ops_ascend._invoke_quant_matmul(
        _w8a8, x, 0.02, w, 0.03,
        torch_npu=SimpleNamespace(npu_trans_quant_param=_trans),
    )
    assert result.dtype == torch.float16
    assert [kind for kind, _ in calls] == ["trans", "matmul"]
    assert float(calls[0][1][0]) == pytest.approx(0.0006)


def test_w8a8_native_float_scale_without_pack_helper() -> None:
    from types import SimpleNamespace

    x = torch.zeros(64, 64, dtype=torch.int8)
    w = torch.zeros(64, 64, dtype=torch.int8)

    def _w8a8(a, b, scale, *, output_dtype):
        assert a is x and b is w
        assert scale.dtype == torch.float32
        assert float(scale[0]) == pytest.approx(0.0006)
        assert output_dtype == torch.float16
        return torch.zeros(64, 64, dtype=output_dtype)

    result = ops_ascend._invoke_quant_matmul(
        _w8a8, x, 0.02, w, 0.03,
        torch_npu=SimpleNamespace(),
    )
    assert result.shape == (64, 64)


def test_w8a8_native_retries_float_scale_when_packed_rejected() -> None:
    from types import SimpleNamespace

    x = torch.zeros(64, 64, dtype=torch.int8)
    w = torch.zeros(64, 64, dtype=torch.int8)
    tried = []

    def _w8a8(a, b, scale, *, output_dtype):
        tried.append(scale.dtype)
        if scale.dtype == torch.int64:
            raise TypeError("mock: packed scale not supported by this version")
        return torch.zeros(64, 64, dtype=output_dtype)

    result = ops_ascend._invoke_quant_matmul(
        _w8a8, x, 0.02, w, 0.03,
        torch_npu=SimpleNamespace(npu_trans_quant_param=lambda s: s.to(torch.int64)),
    )
    assert tried == [torch.int64, torch.float32]
    assert result.shape == (64, 64)
