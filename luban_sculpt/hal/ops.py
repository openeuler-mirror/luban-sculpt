"""HAL 算子注册表：厂商算子的发现、探测与调用。

设计对齐 luban_sculpt.modifiers.registry：builtin + entry_points 双通道。

- HalOp：算子基类，子类实现 _probe()（本机是否可用）与 __call__（真执行）。
- register_op("name")：内置注册装饰器。
- resolve_op(name)：优先 entry_points（luban_sculpt.hal_ops 组），其次内置表。
- generic_fake_quant：通用兜底算子，厂商算子不可用时退回。
"""

from __future__ import annotations

import abc
import functools
from importlib.metadata import entry_points
from typing import Any, Callable, Type

from luban_sculpt.log import get_logger

logger = get_logger(__name__)

HalOpClass = Type["HalOp"]

_BUILTIN_OPS: dict[str, HalOpClass] = {}

# 进程级探测缓存：按算子名记录 _probe 结果，避免重复探测
_AVAILABILITY_CACHE: dict[str, bool] = {}

# entry_points 组名：第三方可在自己的包里 @register_op 或直接声明
# [project.entry-points."luban_sculpt.hal_ops"]
# my_op = "my_pkg.ops:MyOp"
ENTRY_POINTS_GROUP = "luban_sculpt.hal_ops"


class HalOp(abc.ABC):
    """HAL 算子抽象：``_probe`` 决定可用性，``__call__`` 为真实执行入口。"""

    #: 算子名（由 register_op 注入或子类覆盖）
    name: str = ""


    last_call_native: bool = True

    @abc.abstractmethod
    def _probe(self) -> bool:
        """本机探测：返回该算子是否真实可用（依赖/设备/函数签名齐备）。"""

    @abc.abstractmethod
    def __call__(self, x: Any, weight: Any = None, **kwargs: Any) -> Any:
        """执行算子；输入输出均为真实张量。"""

    def available(self) -> bool:
        """``_probe`` 结果（进程级缓存）：同名算子只在进程内真探测一次。"""
        key = self.name or self.__class__.__qualname__
        if key not in _AVAILABILITY_CACHE:
            try:
                _AVAILABILITY_CACHE[key] = bool(self._probe())
            except Exception as exc:  # noqa: BLE001 — 算子探测不允许炸掉流水线
                logger.warning("hal op %s probe error: %s", key, exc)
                _AVAILABILITY_CACHE[key] = False
            logger.info("hal op %s available=%s", key, _AVAILABILITY_CACHE[key])
        return _AVAILABILITY_CACHE[key]

    def reset_availability_cache(self) -> None:
        """清除本算子的探测缓存（测试用）。"""
        _AVAILABILITY_CACHE.pop(self.name or self.__class__.__qualname__, None)


def register_op(name: str) -> Callable[[HalOpClass], HalOpClass]:
    """内置算子注册装饰器：``@register_op("npu_fused_matmul_scale")``。"""

    def _wrap(cls: HalOpClass) -> HalOpClass:
        cls.name = name
        if name in _BUILTIN_OPS:
            logger.warning("hal op %s re-registered (override)", name)
        _BUILTIN_OPS[name] = cls
        return cls

    return _wrap


def _discover_entry_point_ops() -> dict[str, HalOpClass]:
    mapping: dict[str, HalOpClass] = {}
    try:
        eps = entry_points(group=ENTRY_POINTS_GROUP)
    except TypeError:
        eps = entry_points().get(ENTRY_POINTS_GROUP, [])
    for ep in eps:
        try:
            mapping[ep.name] = ep.load()
        except Exception as exc:  # noqa: BLE001 — 单个 ep 坏不影响其余
            logger.warning("hal op entry-point %s load failed: %s", ep.name, exc)
    return mapping


@functools.lru_cache(maxsize=1)
def _vendor_op_modules() -> None:
    """导入随包内置的厂商算子模块，触发其 @register_op 副作用。"""
    # 顺序无所谓；任一模块缺依赖不影响注册表本身
    from luban_sculpt.hal import ops_ascend  # noqa: F401


def resolve_op(name: str) -> HalOp | None:
    """按名字解析算子实例：entry_points 优先，其次内置表；未注册返回 None。"""
    _vendor_op_modules()
    discovered = _discover_entry_point_ops()
    cls = discovered.get(name) or _BUILTIN_OPS.get(name)
    if cls is None:
        return None
    try:
        return cls()
    except Exception as exc:  # noqa: BLE001
        logger.warning("hal op %s instantiate failed: %s", name, exc)
        return None


def list_op_names() -> list[str]:
    """内置 + entry_points 全部已注册算子名。"""
    _vendor_op_modules()
    names = set(_BUILTIN_OPS) | set(_discover_entry_point_ops())
    return sorted(names)


def clear_availability_cache() -> None:
    """清空进程级探测缓存（测试/环境切换用）。"""
    _AVAILABILITY_CACHE.clear()


# ---------------------------------------------------------------------------
# 通用兜底算子：厂商融合算子不可用时的数值等价替身
# ---------------------------------------------------------------------------


@register_op("generic_fake_quant")
class GenericFakeQuantOp(HalOp):
    """通用 fake-quant：round-to-nearest 对称量化，只依赖 torch（无 torch 则不可用）。"""

    def _probe(self) -> bool:
        try:
            import torch  # noqa: F401

            return True
        except ImportError:
            return False

    def __call__(
        self,
        x: Any,
        weight: Any = None,
        *,
        scale: Any = None,
        num_bits: int = 8,
        **_: Any,
    ) -> Any:
        import torch

        t = x.detach().float()
        qmax = 2 ** (num_bits - 1) - 1
        if scale is None:
            amax = torch.amax(torch.abs(t))
            scale = torch.clamp(amax, min=1e-12) / qmax
        q = torch.clamp(torch.round(t / scale), -qmax - 1, qmax)
        return q * scale
