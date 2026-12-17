"""FEMM magnetostatic backend - NOT IMPLEMENTED YET.

House rule: degrade with a clear error, never a fake result. This module is
the declared home for a future FEMM (Finite Element Method Magnetics) route
for the magnetics domain. Until implemented, every entry point raises
RunnerError so callers surface an honest 'not implemented', not a computed
guess. Mirrors the dhk pattern: the elmer/axi2d backends are the implemented
routes today.
"""

from __future__ import annotations

from typing import Any

from power_electronics_mcp.core.runner import RunnerError

_NOT_IMPLEMENTED = (
    "FEMM backend is not implemented in this version - use the "
    "elmer (3D) or axi2d (2D axisymmetric) magnetics backend instead"
)


def run_femm_magnetics(t, **kwargs: Any) -> dict[str, Any]:
    raise RunnerError(_NOT_IMPLEMENTED)


def availability() -> dict[str, Any]:
    return {"ok": False, "detail": _NOT_IMPLEMENTED}
