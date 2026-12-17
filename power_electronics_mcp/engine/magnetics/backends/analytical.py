"""Analytical magnetics facade: iGSE core loss, litz R_ac, R_ac ladder.

The analytical magnetics route for the domain tools. The implementation
modules physically live here in the backends (moved out of engine/magnetics
during the engine restructure): coreloss.py, litz.py, rac_ladder.py.

    from power_electronics_mcp.engine.magnetics.backends.analytical import (
        BandSteinmetz, Ladder, Litz, fit, fit_band, fit_ladder, ...,
    )
"""

from power_electronics_mcp.engine.magnetics.backends.coreloss import (
    BandSteinmetz,
    Steinmetz,
    fit,
    fit_band,
    load_points,
)
from power_electronics_mcp.engine.magnetics.backends.litz import (
    Litz,
    delta,
    g_prox,
    r_skin_per_m,
)
from power_electronics_mcp.engine.magnetics.backends.rac_ladder import (
    Ladder,
    fit_ladder,
)

__all__ = [
    "BandSteinmetz",
    "Ladder",
    "Litz",
    "Steinmetz",
    "delta",
    "fit",
    "fit_band",
    "fit_ladder",
    "g_prox",
    "load_points",
    "r_skin_per_m",
]
