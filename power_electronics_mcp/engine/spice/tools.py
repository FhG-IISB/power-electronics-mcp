"""Spice tools: home for general SPICE netlist runners (ngspice backend).

The DAB recipe driver (ngspice_dab_sps) is a converter-specific tool and lives in
modules/circuit/tools.py (it drives engine/spice/backends/ngspice.py). A general
SPICE run tool belongs here when one is added.
"""

from __future__ import annotations

from typing import Any


class SpiceTools:
    """General SPICE runners (mixin placeholder: no registered tools yet)."""


TOOLS: list[Any] = []
