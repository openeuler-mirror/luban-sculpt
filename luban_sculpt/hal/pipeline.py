"""HAL: calib kernel, encoding, layout, distributed calib."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from luban_sculpt.contracts import CalibFusion, HwDecision, WeightLayout
from luban_sculpt.hal.ops import resolve_op
from luban_sculpt.log import get_logger

logger = get_logger(__name__)

CalibFn = Callable[..., Any]


@dataclass
class HALPipeline:
    """硬件抽象层：校准 kernel 选择（经算子注册表真调度）、编码/布局 repack。"""

    hw: HwDecision
    repack_log: list[str] = field(default_factory=list)

    # 校准 kernel 选择，看底下硬件是什么这边选什么
    def select_calib_kernel(self) -> str:
        """按 calib_fusion 返回 NPU/CUDA 融合或 generic fake-quant 内核名。"""
        if self.hw.calib_fusion == CalibFusion.CUBE_FUSED_MATMUL_SCALE:
            return "npu_fused_matmul_scale"
        if self.hw.calib_fusion == CalibFusion.SIMT_SPLIT_EPILOGUE:
            return "hipblas_gemm_epilogue"
        return "generic_fake_quant"

    def calib_forward(
        self, layer_name: str, tensor: Any, weight: Any = None, **kwargs: Any
    ) -> Any:
        """校准前向：经算子注册表 dispatch 到真实厂商算子。

        - 真张量 → 调 ``select_calib_kernel`` 对应的算子；算子已注册但本机不可用时
          仍调用（算子内部自带优雅降级，如 NPU 融合算子退回 torch.matmul），
          ``repack_log`` 诚实标注 ``<kernel>(degraded)``；调用异常才退通用兜底；
        - ``tensor is None``（dry-run/stub 后端）→ 仅记录选择行为，标注 (stub)，不代表执行。
        """
        kernel = self.select_calib_kernel()
        if tensor is None:
            self.repack_log.append(f"calib_kernel:{kernel}(stub)")
            return {"kernel": kernel, "layer": layer_name, "tensor_ref": None}

        op = resolve_op(kernel)
        if op is not None:
            impl = kernel if op.available() else f"{kernel}(degraded)"
            try:
                out = op(tensor, weight, **kwargs)
                # available() 只代表预探测通过；真实调用时仍可能因输入设备、
                # 参数或运行期错误走算子内部模拟路径，日志必须以实际调用结果为准。
                if getattr(op, "last_call_native", True) is False:
                    impl = f"{kernel}(degraded)"
                self.repack_log.append(f"calib_kernel:{impl}")
                return out
            except Exception as exc:  # noqa: BLE001 — 执行路径不得裸死
                logger.warning(
                    "hal calib kernel %s failed (%s); falling back to generic_fake_quant",
                    kernel,
                    exc,
                )

        fallback = resolve_op("generic_fake_quant")
        if fallback is None or not fallback.available():
            raise RuntimeError(
                f"hal calib kernel {kernel} unusable and generic fallback missing"
            )
        self.repack_log.append(f"calib_kernel:generic_fake_quant(fallback_for:{kernel})")
        return fallback(tensor, weight, **kwargs)

    def encoding_adaptor(self, weights: dict[str, Any]) -> dict[str, Any]:
        """按 fp8_encoding 标记权重编码路径并记录 repack_log。"""
        enc = self.hw.fp8_encoding.value
        self.repack_log.append(f"encoding:{enc}")
        return {**weights, "_encoding": enc}

    def layout_transform(self, weights: dict[str, Any]) -> dict[str, Any]:
        """按 weight_layout 做 NZ/对齐/CT pack 变换（stub 仅打标）。"""
        layout = self.hw.weight_layout
        if layout == WeightLayout.FRACTAL_NZ:
            self.repack_log.append("layout:fractal_nz")
            return {**weights, "_layout": "fractal_nz"}
        if layout == WeightLayout.ROW_MAJOR_ALIGN:
            self.repack_log.append("layout:row_major_align_256")
            return {**weights, "_layout": "row_major_align_256"}
        self.repack_log.append("layout:ct_pack")
        return weights

    def plan_distributed_calib(self, world_size: int) -> dict[str, Any]:
        """返回分布式校准拓扑与 TP/通信后端配置。"""
        return {
            "topology": self.hw.parallel_topology.value,
            "tp_split": self.hw.tp_split_hint,
            "comm": self.hw.comm_backend,
            "world_size": world_size,
        }

    def repack_for_save(self, weights: dict[str, Any]) -> dict[str, Any]:
        """落盘前串联 encoding → layout。"""
        w = self.encoding_adaptor(weights)
        return self.layout_transform(w)
