"""Analytical circuit facade: DAB analytics, device models/loss LUTs, gate drive.

The analytical route for the circuit-domain tools. The physics lives in
engine/circuit (dab/, gatedrive/, devices/) and is re-exported here so tools
depend on ONE backend surface.

    from power_electronics_mcp.engine.circuit.backends.analytical import (
        L1Table, SwLoss, build, evaluate, metrics, solve_phi, ...,
    )
"""

from power_electronics_mcp.modules.circuit.dab import cycle_vec as dab_cycle_vec
from power_electronics_mcp.modules.circuit.dab import modulation as dab_modulation
from power_electronics_mcp.modules.circuit.dab.analytic import (
    metrics,
    solve_phi,
    waveform,
)
from power_electronics_mcp.modules.circuit.dab.design import (
    DesignModel,
    L1Table,
    best_per_family,
)
from power_electronics_mcp.modules.circuit.devices.model import build
from power_electronics_mcp.modules.circuit.devices.swloss import SwLoss, dab_losses
from power_electronics_mcp.modules.circuit.devices.zvs import evaluate, summary
from power_electronics_mcp.modules.circuit.gatedrive import (
    analytic as gatedrive_analytic,
)
from power_electronics_mcp.modules.circuit.gatedrive.edges import (
    partner_turn_off,
    partner_turn_on,
)
from power_electronics_mcp.modules.circuit.gatedrive.victim import GateLoop, simulate

__all__ = [
    "DesignModel",
    "GateLoop",
    "L1Table",
    "SwLoss",
    "best_per_family",
    "build",
    "dab_cycle_vec",
    "dab_losses",
    "dab_modulation",
    "evaluate",
    "gatedrive_analytic",
    "metrics",
    "partner_turn_off",
    "partner_turn_on",
    "simulate",
    "solve_phi",
    "summary",
    "waveform",
]
