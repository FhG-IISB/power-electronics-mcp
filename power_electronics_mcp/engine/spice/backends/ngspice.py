from __future__ import annotations

from pathlib import Path

import numpy as np

from power_electronics_mcp.core._base import _np
from power_electronics_mcp.core.runner import RunnerError


def run_ngspice_dab_sps(
    t,
    vin_v: float,
    vout_v: float,
    p_nom_w: float,
    f_hz: float,
    l_sig_uh: float,
    n_turns: float = 1.0,
    dead_ns: float = 100.0,
    switch: str = "smooth",
    rac_f_hz: list[float] | None = None,
    rac_r_ohm: list[float] | None = None,
):
    """DAB SPS operating point in ngspice via the verified recipe template (fast smooth-switch model).
    Transformer: series L_σ + magnetising L_m on the primary, ideal secondary (n = n_turns).
    With rac_f_hz/rac_r_ohm (R_ac(f) points) the primary winding becomes a fitted Rac ladder.
    Requires ngspice on PATH."""
    import importlib.util
    import sys as _sys

    from power_electronics_mcp.engine.magnetics.backends.rac_ladder import (
        Ladder,
        fit_ladder,
    )

    if (rac_f_hz is None) != (rac_r_ohm is None):
        raise RunnerError(
            "rac_f_hz and rac_r_ohm must be given together (or both omitted)"
        )
    recipe = (
        t.kb.parent / "knowledge" / "demo_dab" / "recipes" / "dab_sps_power_control.py"
    )
    if not recipe.is_file():
        raise RunnerError(f"ngspice DAB template not found: {recipe}")
    spec = importlib.util.spec_from_file_location("dab_spice_recipe", recipe)
    mod = importlib.util.module_from_spec(spec)
    _sys.modules["dab_spice_recipe"] = mod
    spec.loader.exec_module(mod)
    v = vout_v * n_turns
    l_sig = l_sig_uh * 1e-6
    l_m = max(10 * l_sig, 1e-3 * n_turns * n_turns)
    if rac_f_hz is not None:
        f = np.asarray(rac_f_hz, float)
        r = np.asarray(rac_r_ohm, float)
        if len(f) != len(r) or len(f) < 2:
            raise RunnerError(
                "rac_f_hz and rac_r_ohm must be equal-length lists with >= 2 points"
            )
        if np.any(f <= 0.0) or np.any(r <= 0.0):
            raise RunnerError("rac_f_hz and rac_r_ohm must all be positive")
        lad = fit_ladder(f, r, float(r[0]), l_sig, n_sec=20, f_lo=1e3, f_hi=200e6)
        if lad.L_main < 0.0:
            raise RunnerError(
                f"fitted ladder low-frequency inductance exceeds L_sigma ({l_sig_uh} uH) - increase L_sigma or reduce the ladder's low-frequency inductance"
            )
        lad_p = lad
        winding_model = "rac-ladder"
    else:
        lad_p = Ladder(
            R0=1e-3, Rk=np.array([], float), tau=np.array([], float), L_main=l_sig
        )
        winding_model = "ideal"
    lad_s = Ladder(
        R0=1e-3, Rk=np.array([], float), tau=np.array([], float), L_main=l_sig
    )
    c = mod.Case(
        f=f_hz,
        L_sigma=l_sig,
        L_m=l_m,
        ladP=lad_p,
        ladS=lad_s,
        I_set=p_nom_w / max(v, 1.0),
        phi0=0.3,
        t_dead=dead_ns * 1e-9,
        n_per=100,
        n_avg=4,
        reltol=1e-4,
        maxstep_div=400,
        ic_mag=True,
        dc_loop=True,
        tau_ctrl=10.0,
        edge=2e-9,
        switch="smooth",
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        res = mod.run(c, Path(td), "dab", timeout=600)
    out = {
        k: (_np(v) if not isinstance(v, (str, dict, list)) else v)
        for k, v in res.items()
    }
    out["winding_model"] = winding_model
    return out
