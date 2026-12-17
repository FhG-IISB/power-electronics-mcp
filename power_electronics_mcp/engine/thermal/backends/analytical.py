"""Analytical thermal facade: spreading resistance + Zth networks (Cauer/Foster).

The analytical thermal route for the domain tools. Implementation modules
physically live here (moved out of engine/thermal during the restructure):
spreading.py, zth.py.

    from power_electronics_mcp.engine.thermal.backends.analytical import (
        Contact, Layer, Rect, cauer_step, foster_fit, foster_to_cauer, ...,
    )
"""

from power_electronics_mcp.engine.thermal.backends.spreading import (
    Contact,
    Layer,
    Rect,
    rmatrix,
    rmatrix_converged,
    spreading_resistance,
    stack_impedance,
)
from power_electronics_mcp.engine.thermal.backends.zth import (
    cauer_step,
    foster_fit,
    foster_to_cauer,
    foster_z,
)

__all__ = [
    "Contact",
    "Layer",
    "Rect",
    "cauer_step",
    "foster_fit",
    "foster_to_cauer",
    "foster_z",
    "rmatrix",
    "rmatrix_converged",
    "spreading_resistance",
    "stack_impedance",
]
