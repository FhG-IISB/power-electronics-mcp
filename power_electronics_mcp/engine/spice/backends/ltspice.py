"""LTSpice backend - NOT IMPLEMENTED YET.

House rule: degrade with a clear error, never a fake result. The declared
home for a future LTSpice route of the spice domain (ngspice.py is the
implemented backend today). Entry points raise RunnerError so the degrade is
explicit and honest.
"""

from __future__ import annotations

from typing import Any

from power_electronics_mcp.core.runner import RunnerError

_NOT_IMPLEMENTED = (
    "LTSpice backend is not implemented in this version - use the ngspice "
    "backend (ngspice_dab_sps) instead"
)


def run_ltspice(t, **kwargs: Any) -> dict[str, Any]:
    raise RunnerError(_NOT_IMPLEMENTED)


def availability() -> dict[str, Any]:
    return {"ok": False, "detail": _NOT_IMPLEMENTED}
