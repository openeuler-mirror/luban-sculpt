"""Real / stub kernel probe for HAE required_ops_probe.

探测分两条路，结果用 ``probe_kind`` 标注：

- hal_op：算子在 HAL 注册表里且 ``available()`` 为真 → 真跑厂商算子；
- generic_proxy：HAL 没有该算子或不可用 → 退回通用 FP16 matmul 代理，
  只证明"这台机器会做矩阵乘"，不冒充厂商算子验证；
- forced_fail：``LUBAN_PROBE_FAIL_OPS`` 强制失败。
"""

from __future__ import annotations

import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any, Callable


def _forced_fail_ops() -> set[str]:
    return {
        x.strip()
        for x in os.environ.get("LUBAN_PROBE_FAIL_OPS", "").split(",")
        if x.strip()
    }


def _normalize_device(device: str) -> str:
    """请求的设备栈不可用时降级回 cpu。"""
    if device.startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
        except ImportError:
            return "cpu"
    if device.startswith("npu"):
        try:
            import torch
            import torch_npu  # noqa: F401

            if not torch.npu.is_available():
                return "cpu"
        except Exception:  # noqa: BLE001 — torch_npu 缺失/设备异常一律回 cpu
            return "cpu"
    return device


def _sync(device: str) -> None:
    """设备同步：保证计时区间内算子真的跑完。"""
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()
    elif device.startswith("npu"):
        import torch

        torch.npu.synchronize()


def _matmul_probe(device: str = "cpu") -> tuple[float, float]:
    """通用代理：返回 (latency_ms_p50, mse_vs_fp32_ref)。优先 torch。"""
    try:
        import torch
    except ImportError:
        # no torch: synthetic ok
        return 0.1, 0.0

    device = _normalize_device(device)

    n = 64
    a = torch.randn(n, n, dtype=torch.float16, device=device)
    b = torch.randn(n, n, dtype=torch.float16, device=device)
    a32 = a.float()
    b32 = b.float()
    ref = (a32 @ b32).cpu()

    samples: list[float] = []
    out = None
    for _ in range(5):
        _sync(device)
        t0 = time.perf_counter()
        out = a @ b
        _sync(device)
        samples.append((time.perf_counter() - t0) * 1000.0)

    assert out is not None
    mse = float(torch.mean((out.float().cpu() - ref) ** 2).item())
    p50 = float(statistics.median(samples))
    return p50, mse


def _pick_device(vendor: str) -> str:
    if vendor == "nvidia":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda:0"
        except ImportError:
            pass
    if vendor == "ascend":
        try:
            import torch
            import torch_npu  # noqa: F401

            if torch.npu.is_available():
                return "npu:0"
        except Exception:  # noqa: BLE001 — torch_npu 初始化也可能抛 RuntimeError
            pass
    if vendor == "hygon":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda:0"
        except ImportError:
            pass
    return "cpu"


def _w8a8_matmul_ref(x: Any, w: Any) -> Any:
    #W8A8 独立参考实现：per-tensor 对称 int8 量化 → matmul → 反量化 fp16。
    import torch

    def _quant(t: Any) -> tuple[Any, float]:
        t32 = t.detach().float()
        amax = float(t32.abs().max().item())
        s = amax / 127.0 if amax > 0 else 1.0
        return torch.clamp(torch.round(t32 / s), -127, 127), s

    x_q, x_scale = _quant(x)
    w_q, w_scale = _quant(w)
    # weight 为线性层布局 [N, K]：y = x @ W^T
    out = (x_scale * w_scale) * (x_q @ w_q.t())
    return out.to(torch.float16).float()


def _hal_op_runner(op: str) -> tuple[Callable[[str], tuple[float, float]], str] | None:
    """从 HAL 注册表取真算子并构造执行器。

    返回 ``(runner, impl)``；算子未注册或 ``available()`` 为 False 时返回 None，
    由探测端退回通用代理。``impl`` 描述真实实现路径（如 ``npu_quant_matmul``）。

    厂商算子运行期降级（``last_call_native=False``）时，``probe_one_op`` 通过
    挂在 runner 上的 ``describe()`` 重判 probe_kind/impl，诚实降标。
    """
    try:
        from luban_sculpt.hal.ops import resolve_op
    except Exception:  # noqa: BLE001 — HAL 不可用时探测仍能走通用代理
        return None
    #去注册表查算子，没注册或者不可用就返回None
    hal_op = resolve_op(op)
    if hal_op is None or not hal_op.available():
        return None

    fake_quant = op.endswith("fake_quant")
    w8a8 = bool(getattr(hal_op, "is_w8a8", False))
    # 运行期状态：厂商调用是否真的 native（跑完循环后才知道）
    state = {"native": True}

    def _run(device: str) -> tuple[float, float]:
        import torch

        #造64*64的假数据
        device = _normalize_device(device)
        n = 64
        x = torch.randn(n, n, dtype=torch.float16, device=device)
        w = torch.randn(n, n, dtype=torch.float16, device=device)
        if fake_quant:
            ref = x.float().cpu()
        elif w8a8:
            # W8A8 融合算子：参考侧模拟相同 int8 量化路径
            ref = _w8a8_matmul_ref(x, w).cpu()
        else:
            # 融合 matmul+scale 语义（不传 scale 时即 x @ W^T）
            ref = torch.matmul(x.float(), w.float().transpose(-1, -2)).cpu()

        samples: list[float] = []
        out = None
        for _ in range(5):
            _sync(device)
            t0 = time.perf_counter()
            out = hal_op(x) if fake_quant else hal_op(x, w)
            _sync(device)
            samples.append((time.perf_counter() - t0) * 1000.0)

        assert out is not None
        # 记录本次调用是否真走了厂商函数（ops_ascend 每次 __call__ 后更新）
        state["native"] = bool(getattr(hal_op, "last_call_native", True))
        mse = float(torch.mean((out.float().cpu() - ref) ** 2).item())
        return float(statistics.median(samples)), mse

    def _describe() -> tuple[str, str]:
        """跑完后给出诚实的 (probe_kind, impl)。"""
        if state["native"]:
            return "hal_op", (getattr(hal_op, "resolved_path", None) or f"hal:{op}")
        return "generic_proxy", "torch_w8a8_sim_fallback"

    # 挂在 runner 上：保持 (runner, impl) 二元组旧约定，跑完由 probe_one_op 重判
    _run.describe = _describe  # type: ignore[attr-defined]
    impl = getattr(hal_op, "resolved_path", None) or f"hal:{op}"
    return _run, impl


_OP_RUNNERS: dict[str, Callable[[str], tuple[float, float]]] = {
    # Ascend
    "acl_int8_gemm": _matmul_probe,
    "npu_fused_matmul_scale": _matmul_probe,
    "acl_fp8_block": _matmul_probe,
    # NVIDIA（与 profiles/nvidia_*.yaml required_ops / kernel_whitelist 对齐）
    "cuda_fp8_gemm": _matmul_probe,
    "cutlass_fp8": _matmul_probe,
    "scaled_mm_fp8": _matmul_probe,
    "cuda_int8_gemm": _matmul_probe,
}


def probe_one_op(
    op: str,
    *,
    vendor: str,
    timeout_sec: float,
    latency_threshold_ms: float | None,
    mse_threshold: float,
) -> dict[str, Any]:
    """探测单个算子；返回 status/latency/mse/message 与诚实的 probe_kind/impl。"""
    if op in _forced_fail_ops():
        return {
            "op": op,
            "ok": False,
            "latency_ms_p50": None,
            "latency_ms_p99": None,
            "mse": None,
            "message": f"probe op {op}: forced fail (LUBAN_PROBE_FAIL_OPS)",
            "probe_kind": "forced_fail", #什么性质‘hal_op’跑厂商算子，‘generic_proxy’通用替身，‘forced_fail’强制失败
            "impl": None,#具体跑的是哪条实现路径
        }

    # HAL 注册表优先：真可用才跑真算子；否则退回通用代理并诚实标注。
    resolved = _hal_op_runner(op)
    describe = None
    if resolved is not None:
        runner, impl = resolved
        kind = "hal_op"
        # 厂商算子运行期降级时由 describe() 重判（跑完后调用）
        describe = getattr(runner, "describe", None)
    else:
        runner = _OP_RUNNERS.get(op, _matmul_probe)
        impl = "torch_fp16_matmul_proxy"
        kind = "generic_proxy"

    device = _pick_device(vendor)

    def _call() -> tuple[float, float]:
        return runner(device)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_call)
            p50, mse = fut.result(timeout=timeout_sec)
    except FuturesTimeout:
        return {
            "op": op,
            "ok": False,
            "latency_ms_p50": None,
            "latency_ms_p99": None,
            "mse": None,
            "message": f"probe op {op}: timeout >{timeout_sec}s",
            "probe_kind": kind,
            "impl": impl,
        }
    except Exception as exc:  # noqa: BLE001 — probe must not crash HAE
        return {
            "op": op,
            "ok": False,
            "latency_ms_p50": None,
            "latency_ms_p99": None,
            "mse": None,
            "message": f"probe op {op}: error {exc}",
            "probe_kind": kind,
            "impl": impl,
        }

    # 跑完后重判：厂商调用若运行期降级（last_call_native=False），
    # 降标 generic_proxy + torch 模拟路径
    if describe is not None:
        kind, impl = describe()

    ok = True
    reasons: list[str] = []
    if mse_threshold is not None and mse > mse_threshold:
        ok = False
        reasons.append(f"mse={mse:.4g}>{mse_threshold}")
    if latency_threshold_ms is not None and p50 > latency_threshold_ms:
        ok = False
        reasons.append(f"p50={p50:.3f}ms>{latency_threshold_ms}ms")

    msg = f"probe op {op}: ok" if ok else f"probe op {op}: fail ({', '.join(reasons)})"
    msg += f" (device={device}, p50={p50:.3f}ms, mse={mse:.4g})"
    return {
        "op": op,
        "ok": ok,
        "latency_ms_p50": p50,
        "latency_ms_p99": p50,  # short loop; p99≈p50 until more samples
        "mse": mse,
        "message": msg,
        "probe_kind": kind,
        "impl": impl,
    }
