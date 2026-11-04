"""Ascend HAL W8A8 operator capability check (not a quantization scheduler).

For a W8A8 (INT8 x INT8 -> FP16) matrix multiplication, use
``torch_npu.npu_quant_matmul``.  ``npu_quant_matmul_dequant`` has different
inputs (including a FP16 activation on supported paths); its presence must
never be mistaken for W8A8 support.

A native operator is reported as available only after a real, numerically
checked invocation on NPU.  If unavailable, the standalone probe may run a
PyTorch reference, explicitly marked ``generic_proxy``.
"""

from __future__ import annotations

from typing import Any, Callable

from luban_sculpt.hal.ops import HalOp, register_op
from luban_sculpt.log import get_logger

logger = get_logger(__name__)

# Only these APIs implement the intended W8A8 INT8 x INT8 matmul semantic.
# Do NOT fall back to npu_quant_matmul_dequant: it is a different operation.
_NPU_QUANT_MATMUL_CANDIDATES: tuple[str, ...] = (
    "npu_quant_matmul",
    "npu.npu_quant_matmul",
)

# 模块级解析缓存：(attr_path, fn) 或 "absent"
_RESOLVED: tuple[str, Callable[..., Any]] | str | None = None


def _fake_quant_int8(t: Any) -> tuple[Any, float]:
    """per-tensor 对称 int8 量化：返回 (int8 张量, scale)。

    注意：此公式与探测端 ``hae/probe_ops._w8a8_matmul_ref`` 的参考量化保持
    语义一致（两侧独立实现，交叉验证）。
    """
    import torch

    t32 = t.detach().float()
    amax = float(t32.abs().max().item())
    scale = amax / 127.0 if amax > 0 else 1.0
    q = torch.clamp(torch.round(t32 / scale), -127, 127).to(torch.int8)
    return q, scale


def _import_torch_npu() -> Any | None:
    try:
        import torch_npu

        return torch_npu
    except Exception as exc:  # noqa: BLE001 — torch_npu 初始化失败也视为不可用
        logger.warning("torch_npu import failed: %s", exc)
        return None


def _npu_device_ready() -> bool:
    try:
        import torch

        return bool(getattr(torch, "npu", None)) and torch.npu.is_available()
    except Exception:  # noqa: BLE001
        return False


def _resolve_npu_fn(torch_npu: Any) -> tuple[str, Callable[..., Any]] | None:
    """按候选路径解析真实函数；返回 (attr_path, fn) 或 None。"""
    for path in _NPU_QUANT_MATMUL_CANDIDATES:
        obj: Any = torch_npu
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and callable(obj):
            return path, obj
    return None


def _cached_resolve() -> tuple[str, Callable[..., Any]] | str | None:
    """带模块缓存的解析：探测阶段解析过就不重复找。"""
    global _RESOLVED
    if _RESOLVED is None:
        torch_npu = _import_torch_npu()
        _RESOLVED = _resolve_npu_fn(torch_npu) if torch_npu is not None else "absent"
    return None if _RESOLVED == "absent" else _RESOLVED


def _invoke_quant_matmul(
    fn: Callable[..., Any],
    x_q: Any,
    x_scale: float,
    w_q_t: Any,
    w_scale: float,
    *,
    torch_npu: Any,
) -> Any:
    """调用 W8A8 内核（3 个位置参数）。

    x_scale * w_scale 即输出反量化 scale；优先用 ``npu_trans_quant_param``
    把 float32 scale 打包成内核要求的 int64 表示，打包不可用或被拒时
    才退回裸 float32。
    """
    import torch

    fused = torch.tensor(
        [x_scale * w_scale], dtype=torch.float32, device=x_q.device
    )
    trans = getattr(torch_npu, "npu_trans_quant_param", None)
    if callable(trans):
        try:
            packed_scale = trans(fused)
        except (TypeError, RuntimeError) as exc:
            logger.debug("npu_trans_quant_param failed, trying float32 scale: %s", exc)
        else:
            try:
                return fn(x_q, w_q_t, packed_scale, output_dtype=torch.float16)
            except (TypeError, RuntimeError) as exc:
                logger.debug("npu_quant_matmul packed scale rejected: %s", exc)
    # 只用文档规定的 3 个位置参数；不要套用 dequant 版的 4 参数签名。
    return fn(x_q, w_q_t, fused, output_dtype=torch.float16)


@register_op("npu_fused_matmul_scale")
class NpuFusedMatmulScaleOp(HalOp):
    """NPU W8A8 融合量化 matmul：y = (x_int8 @ W_int8^T) * x_scale * w_scale。
    ``x``/``weight`` 均为 fp16 真实张量（weight 为线性层布局 [N, K]），
    内部做 per-tensor 对称 int8 量化后调厂商融合算子。
    """

    #: 探测端据此选择 W8A8 语义的参考实现（对齐量化路径，量化误差不进 MSE）
    is_w8a8 = True

    @property
    def resolved_path(self) -> str | None:
        """探测解析到的 W8A8 原生 API（例如 ``npu_quant_matmul``）。"""
        resolved = _cached_resolve()
        return None if resolved is None else resolved[0]

    def _probe(self) -> bool:
        if _import_torch_npu() is None:
            logger.info("npu_fused_matmul_scale: torch_npu not importable")
            return False
        if not _npu_device_ready():
            logger.info("npu_fused_matmul_scale: no NPU device ready")
            return False
        resolved = _cached_resolve()
        if resolved is None:
            logger.warning(
                "npu_fused_matmul_scale: no candidate API found in torch_npu; "
                "candidates=%s",
                list(_NPU_QUANT_MATMUL_CANDIDATES),
            )
            return False
        # 真跑验证：小规模 W8A8 调用，签名/格式不兼容在此暴露，
        # 避免"解析到函数名"冒充"算子可用"。
        try:
            import torch

            # Align to common Cube tile sizes; 16x16 may be unsupported.
            x = torch.randn(64, 64, dtype=torch.float16, device="npu:0")
            w = torch.randn(64, 64, dtype=torch.float16, device="npu:0")
            out = self.__call__(x, w)
            if out is None or tuple(out.shape) != (64, 64):
                logger.warning("npu_fused_matmul_scale: trial run bad output shape")
                return False
            if not bool(torch.isfinite(out.float()).all()):
                logger.warning("npu_fused_matmul_scale: trial run non-finite output")
                return False
            # An operator can be callable while its scale/transpose semantics
            # are wrong.  Verify on-chip results against an independent W8A8
            # reference before accepting native availability.
            qx, sx = _fake_quant_int8(x)
            qw, sw = _fake_quant_int8(w)
            ref = ((sx * sw) * (qx.float() @ qw.float().t())).to(torch.float16)
            mse = float(torch.mean((out.float() - ref.float()).square()).item())
            if mse >= 0.01:
                logger.warning("npu_fused_matmul_scale: trial run numerical mismatch mse=%g", mse)
                return False
        except Exception as exc:  # noqa: BLE001 — 试跑任何失败都视为不可用
            logger.warning("npu_fused_matmul_scale: trial run failed: %s", exc)
            return False
        if not self.last_call_native:
            logger.warning(
                "npu_fused_matmul_scale: resolved %s but no compatible signature",
                resolved[0],
            )
            return False
        logger.info("npu_fused_matmul_scale verified on device: torch_npu.%s", resolved[0])
        return True

    def __call__(self, x: Any, weight: Any = None, *, scale: Any = None, **_: Any) -> Any:
        import torch

        if weight is None:
            raise ValueError("npu_fused_matmul_scale requires weight")

        x_q, x_scale = _fake_quant_int8(x)
        w_q, w_scale = _fake_quant_int8(weight)
        w_q_t = w_q.t().contiguous()  # 线性层 W=[N,K] → 右矩阵 [K,N]

        # 优先走解析到的真实厂商函数；张量不在 NPU 上或运行期失败时
        # 降级 torch W8A8 模拟（数值等价，语义不冒充）。
        out = None
        resolved = _cached_resolve()
        if resolved is not None and x_q.device.type == "npu":
            try:
                torch_npu = _import_torch_npu()
                if torch_npu is not None:
                    out = _invoke_quant_matmul(
                        resolved[1], x_q, x_scale, w_q_t, w_scale,
                        torch_npu=torch_npu,
                    )
            except Exception as exc:  # noqa: BLE001 — 设备/格式等运行期错误降级
                logger.warning(
                    "npu_fused_matmul_scale native call failed (%s); "
                    "falling back to torch W8A8 simulation",
                    exc,
                )
                out = None
        self.last_call_native = out is not None
        if out is None:
            # torch 等价模拟：dequant = (x_scale * w_scale) * (x_int8 @ W_int8^T)
            # 输出 fp16 对齐 native 算子（W8A8 语义输出低精度）
            out = (x_scale * w_scale) * (x_q.float() @ w_q.float().t())
            out = out.to(torch.float16)
        if scale is not None:
            out = out * scale
        return out
