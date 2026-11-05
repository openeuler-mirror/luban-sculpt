"""Preflight for vendor-owned quantization backends (not an operator probe).

A tool's presence and SoC policy do not establish model compatibility or that
quantization succeeded. Both unknowns remain explicit in the report.
"""
from __future__ import annotations

import os
from typing import Any

from luban_sculpt.hae.profile_fields import profile_soc_key


def _dry_run_requested(backend: str) -> bool:
    env = {"msmodelslim": "LUBAN_MSMODELSLIM_DRY_RUN"}.get(backend)
    return bool(env and os.environ.get(env, "").strip().lower() in {"1", "true", "yes", "on"})


def inspect_backend_compatibility(
    *,
    backend: str,
    scheme: str,
    profile: dict[str, Any],
    backend_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a JSON-ready preflight report; never execute a quantization job."""
    result: dict[str, Any] = {
        "backend": backend,
        "scheme": scheme,
        "status": "not_checked",
        "ok": True,
        "model_support": "not_verified",
        "model_support_note": "Actual model compatibility requires a successful tool run.",
        "required_hal_ops": list(
            ((profile.get("backends") or {}).get(backend) or {}).get("required_hal_ops") or []
        ),
    }
    if backend != "msmodelslim":
        return result  # Path two and other backends are intentionally untouched.

    from luban_sculpt.backends.msmodelslim.check import (
        assert_quant_type_allowed,
        get_chip,
    )
    from luban_sculpt.backends.msmodelslim.runner import (
        is_msmodelslim_available,
        msmodelslim_cli,
    )

    opts = backend_options or {}
    quant_type = str(opts.get("quant_type") or {
        "ascend_fp8": "fp8", "ascend_w4a8": "w4a8"
    }.get(scheme, "w8a8")).lower()
    soc = str(opts.get("ascend_soc") or profile_soc_key(profile) or "")
    installed = is_msmodelslim_available()
    explicit_dry_run = _dry_run_requested(backend)
    result.update({
        "tool": msmodelslim_cli(),
        "tool_available": installed,
        "dry_run_requested": explicit_dry_run,
        "ascend_soc": soc or None,
        "quant_type": quant_type,
    })
    try:
        if not soc:
            raise ValueError("profile has no Ascend SoC")
        chip = get_chip(soc)
        assert_quant_type_allowed(chip, quant_type)
    except (KeyError, ValueError) as exc:
        result.update(status="incompatible", ok=False, reason=str(exc))
        return result
    if explicit_dry_run:
        result.update(
            status="dry_run", ok=True,
            reason="Explicit dry-run: no model quantization will be executed.",
        )
    elif not installed:
        result.update(
            status="unavailable", ok=False,
            reason="msModelSlim CLI is unavailable; install it or explicitly set "
                   "LUBAN_MSMODELSLIM_DRY_RUN=1 to generate a plan only.",
        )
    else:
        result.update(
            status="ready", ok=True,
            reason="CLI and SoC/quant-type policy checked; model support not verified.",
        )
    return result
