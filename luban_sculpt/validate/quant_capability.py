"""Compress-前：量化意图 vs profile / probe / 芯片能力。"""

from __future__ import annotations

from typing import Any

from luban_sculpt.backends.msmodelslim.check import scheme_implies_fp8
from luban_sculpt.contracts import HwDecision, ProbeResult, QuantIntent
from luban_sculpt.hae.profile_fields import (
    expected_infer_runtime,
    profile_fp8_native,
    profile_soc_key,
)
from luban_sculpt.log import get_logger

logger = get_logger(__name__)

# profile schemes 键别名（与 backends.compress_spec 对齐）
_SCHEME_ALIASES: dict[str, tuple[str, ...]] = {
    "w8a8_fp8": ("w8a8_fp8", "fp8_dynamic"),
    "fp8_dynamic": ("fp8_dynamic", "w8a8_fp8"),
    "w4a4_fp4": ("w4a4_fp4", "nvfp4"),
    "nvfp4": ("nvfp4", "w4a4_fp4"),
}


class QuantCapabilityError(RuntimeError):
    """Profile / 探测 / 芯片能力与量化意图不匹配时抛出。"""


def _resolve_scheme_cfg(
    abstract_scheme: str, schemes_cfg: dict[str, Any]
) -> tuple[str, dict[str, Any] | None]:
    """返回 (实际命中的 scheme 名, cfg)；支持别名回退。"""
    if abstract_scheme in schemes_cfg:
        return abstract_scheme, schemes_cfg[abstract_scheme]
    for alt in _SCHEME_ALIASES.get(abstract_scheme, ()):
        if alt in schemes_cfg:
            logger.info(
                "scheme alias %s → profile key %s",
                abstract_scheme,
                alt,
            )
            return alt, schemes_cfg[alt]
    return abstract_scheme, None


def _validate_probe_for_backend(
    intent: QuantIntent, profile: dict[str, Any], probe: ProbeResult
) -> None:
    """Enforce only HAL ops actually used by the selected quantization backend.

    Profiles without an explicit ``required_hal_ops`` policy keep legacy strict
    behaviour. A vendor-owned toolchain can declare an empty list, but stack
    failures / unknown probe failures are never silently ignored.
    """
    cfg = (profile.get("backends") or {}).get(intent.backend) or {}
    if "required_hal_ops" not in cfg:
        if not probe.ok:
            raise QuantCapabilityError(
                f"Probe failed: {probe.missing_ops}. Set LUBAN_* env or fix stack."
            )
        return

    required = set(cfg["required_hal_ops"] or [])
    probed_ops = set(profile.get("required_ops_probe") or [])
    missing = set(probe.missing_ops)
    # Do not waive non-operator issues such as stack version / bad configuration.
    unexpected = {
        m for m in missing - probed_ops
        if not (m.startswith("stack:") and not m.startswith(f"stack:{intent.abstract_scheme}:"))
    }
    if unexpected or (not probe.ok and not missing):
        raise QuantCapabilityError(
            f"Non-operator probe failure for backend {intent.backend}: "
            f"{sorted(unexpected) or probe.messages}"
        )

    measured = {
        item.get("op"): item
        for item in (probe.benchmark or {}).get("ops", [])
        if isinstance(item, dict)
    }
    unverified = sorted(
        op for op in required
        if not (
            measured.get(op, {}).get("ok")
            and measured.get(op, {}).get("probe_kind") == "hal_op"
            and measured.get(op, {}).get("native_verified", True)
        )
    )
    if unverified:
        raise QuantCapabilityError(
            f"Backend {intent.backend} requires native HAL ops not verified: {unverified}"
        )
    ignored = sorted(missing.intersection(probed_ops) - required)
    if ignored:
        logger.warning(
            "backend=%s does not depend on HAL ops %s; probe failures are reported "
            "but do not block vendor-owned quantization",
            intent.backend, ignored,
        )


def validate_intent_profile(
    intent: QuantIntent, hw: HwDecision, profile: dict[str, Any], probe: ProbeResult
) -> None:
    """校验 Intent 与 profile/probe 是否匹配：probe、scheme、backend。"""
    _validate_probe_for_backend(intent, profile, probe)

    schemes_cfg = profile.get("schemes", {})
    resolved_name, scheme_cfg = _resolve_scheme_cfg(intent.abstract_scheme, schemes_cfg)
    if scheme_cfg is None:
        supported = list(schemes_cfg.keys())
        msg = (
            f"abstract_scheme {intent.abstract_scheme!r} not in profile; "
            f"supported: {supported}"
        )
        logger.error(msg)
        raise QuantCapabilityError(msg)
    # 别名命中时写回，后续 compile / manifest 用 profile 真实 key
    if resolved_name != intent.abstract_scheme:
        intent.abstract_scheme = resolved_name
        # scheme 变更后同步 infer_runtime
        runtime = expected_infer_runtime(scheme_cfg)
        if runtime:
            intent.infer_runtime = runtime

    compress = scheme_cfg.get("compress", {})
    allowed_backend = compress.get("backend")
    if allowed_backend and intent.backend != allowed_backend:
        backends = profile.get("backends", {})
        if intent.backend not in backends or not backends[intent.backend].get(
            "enabled", False
        ):
            msg = (
                f"backend {intent.backend!r} not enabled for scheme "
                f"{intent.abstract_scheme!r}"
            )
            logger.error(msg)
            raise QuantCapabilityError(msg)

    # Operator probe failures must not be interpreted as stack gate failures.
    stack_failures = [m for m in probe.missing_ops if m.startswith("stack:")]
    if stack_failures:
        # A stack gate is scoped to the selected scheme. Other schemes may still work.
        relevant = [
            m for m in stack_failures
            if m.startswith(f"stack:{intent.abstract_scheme}:")
        ]
        if relevant:
            raise QuantCapabilityError(
                f"Scheme {intent.abstract_scheme} blocked by stack gate: {relevant}"
            )

    # infer_runtime 由 compile 从 profile 注入；此处仅记录
    logger.info(
        "validate_intent_profile passed scheme=%s backend=%s infer_runtime=%s profile=%s",
        intent.abstract_scheme,
        intent.backend,
        intent.infer_runtime,
        hw.profile_id,
    )


def validate_quant_capability(
    intent: QuantIntent, hw: HwDecision, profile: dict[str, Any], probe: ProbeResult
) -> None:
    """compress 前总检查：``validate_intent_profile`` + FP8 / msmodelslim 约束。"""
    validate_intent_profile(intent, hw, profile, probe)
    schemes = profile.get("schemes", {})
    if intent.abstract_scheme not in schemes:
        msg = f"Unknown scheme: {intent.abstract_scheme}"
        logger.error(msg)
        raise ValueError(msg)

    vendor = (profile.get("vendor") or hw.vendor or "unknown").lower()
    enforce_fp8 = vendor in ("ascend", "nvidia", "hygon")
    fp8_native = profile_fp8_native(profile)
    soc_label = profile_soc_key(profile) or hw.profile_id
    if enforce_fp8 and not fp8_native and scheme_implies_fp8(intent.abstract_scheme):
        msg = (
            f"Scheme {intent.abstract_scheme!r} requires FP8 native compute; "
            f"profile {hw.profile_id} ({soc_label}) is INT8/W8A8 only."
        )
        logger.error(msg)
        raise QuantCapabilityError(msg)
    if intent.backend == "msmodelslim":
        qt = (intent.backend_options or {}).get("quant_type", "")
        if qt and str(qt).lower() == "fp8" and not fp8_native:
            msg = f"quant_type fp8 blocked on {hw.profile_id}"
            logger.error(msg)
            raise QuantCapabilityError(msg)
    logger.info(
        "validate_quant_capability passed scheme=%s fp8_native=%s vendor=%s",
        intent.abstract_scheme,
        fp8_native,
        vendor,
    )
